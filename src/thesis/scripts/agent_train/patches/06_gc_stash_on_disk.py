"""Keep Unsloth's gradient-checkpoint stash (the per-layer inputs "smartly offload gradients" saves on the host)
in file-backed memory on a disk directory instead of pinned host RAM.

The stash is one host buffer per checkpointed layer, sized to the layer input: on Qwen4-35B-A3B about 0.6 MB per
token (9.8 GB at 16k tokens, 19.6 GB at 32k), all allocated with cudaHostAlloc (page-locked, counted as shmem in the
job cgroup). With 27 of 40 layers offloaded to RAM that pushes a 28 GB host past its limit at 16k tokens.

With UNSLOTH_GC_STASH_DIR=<dir> each buffer is instead an unlinked, MAP_SHARED file mapping in <dir>
(torch.from_file). Its pages are page cache: the kernel writes them back to the disk and drops them when the
job's memory runs short, then reads them back in the backward. They are never pinned, so the H2D/D2H copies are
synchronous pageable copies (no prefetch overlap). A daemon thread msyncs every stash mapping, unmaps its pages
(MADV_DONTNEED) and drops them from the page cache (POSIX_FADV_DONTNEED) every UNSLOTH_GC_STASH_FLUSH_S (0.25) s, so dirty stash pages cannot pile up
against the job's memory limit; UNSLOTH_GC_STASH_DROP=0 leaves it to the kernel. Unset: upstream behaviour.

Second edit, always on: unsloth_zoo.sparse_attention._contiguous_rows (the Qwen4 indexed-attention mask check) ran
`visible.sum(-1)` on the T x T bool mask, which torch reduces through an int64 copy: 8 GiB at 32k tokens, 32 GiB at
64k. It now reduces in row chunks with an int32 accumulator (same result).

Third edit, opt-in with UNSLOTH_QSA_SDPA_CHUNK=<rows> (e.g. 2048): Qwen4's query-sparse attention layers take
unsloth's sparse path on sm_70 too, attending per chunk of query rows to the union of their selected keys with the
dense SDPA kernel and a [rows, union] mask, so no T x T selection mask is ever built (transformers' path on sm_70
builds one per layer). Exact up to fp16 rounding.

Fourth edit, opt-in with UNSLOTH_GC_STASH_DIRECT=1 (needs UNSLOTH_GC_STASH_DIR): the file mapping is never touched;
each stash write goes GPU -> pinned bounce slot -> O_DIRECT pwrite on an I/O thread, and the backward reads it back
with O_DIRECT preadv into a slot (reading one index ahead) and copies it to the GPU asynchronously. The mapped-page path
cost ~25 s per 8k step in synchronous pageable copies plus msync.

Fifth edit, opt-in with UNSLOTH_GC_STASH_TIERED=1 (needs UNSLOTH_GC_STASH_DIR): a tiered stash, V100 -> pinned RAM ->
NVMe (the fourth edit's O_DIRECT path), planned at every forward from the free memory then, the latest checkpoints on
the fastest tier and only the earliest spilled (see _StashTiers). Idempotent."""
import importlib.util
import os
import pathlib
import sys


def write_unlinked(path, text):
    """Write via a new file + rename: uv installs hardlinks into its cache, so an in-place write would patch the
    cache (and every venv built from it) too."""
    tmp = path.with_name(path.name + ".unsloth-patch-tmp")
    tmp.write_text(text)
    os.chmod(tmp, path.stat().st_mode)
    os.replace(tmp, path)


spec = importlib.util.find_spec("unsloth_zoo")
if spec is None:
    print("unsloth_zoo not installed, nothing to patch")
    sys.exit(0)
path = pathlib.Path(spec.submodule_search_locations[0]) / "gradient_checkpointing.py"
old = """def _new_host_buffer(numel, dtype):
    nbytes = numel * dtype.itemsize
"""
new = """import ctypes
import ctypes.util
_LIBC = ctypes.CDLL(ctypes.util.find_library("c"), use_errno = True)
_STASH_FDS = {}
_STASH_FLUSHER = []


def _stash_flush_loop():
    import time
    period = float(os.environ.get("UNSLOTH_GC_STASH_FLUSH_S", "0.25"))
    while True:
        time.sleep(period)
        for fd, (ref, nbytes) in list(_STASH_FDS.items()):
            buffer = ref()
            if buffer is None:
                continue
            try:
                addr = buffer.data_ptr()
                _LIBC.msync(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), 4)
                _LIBC.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), 4)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            del buffer


def _close_stash_fd(fd):
    _STASH_FDS.pop(fd, None)
    try:
        os.close(fd)
    except OSError:
        pass


def _file_host_buffer(numel, dtype, directory):
    import tempfile
    import weakref
    os.makedirs(directory, exist_ok = True)
    fd, name = tempfile.mkstemp(prefix = "unsloth_gc_stash_", dir = directory)
    try:
        os.ftruncate(fd, max(1, numel) * dtype.itemsize)
        buffer = torch.from_file(name, shared = True, size = max(1, numel), dtype = dtype)
    finally:
        os.unlink(name)
    if os.environ.get("UNSLOTH_GC_STASH_DROP", "1") != "0" and os.environ.get("UNSLOTH_GC_STASH_DIRECT", "0") != "1":
        _STASH_FDS[fd] = (weakref.ref(buffer), max(1, numel) * dtype.itemsize)
        weakref.finalize(buffer, _close_stash_fd, fd)
        if not _STASH_FLUSHER:
            import threading
            thread = threading.Thread(target = _stash_flush_loop, name = "unsloth-gc-stash-flush", daemon = True)
            thread.start()
            _STASH_FLUSHER.append(thread)
    else:
        os.close(fd)
    return buffer[:numel] if numel < buffer.numel() else buffer


def _new_host_buffer(numel, dtype):
    nbytes = numel * dtype.itemsize
    if os.environ.get("UNSLOTH_GC_STASH_DIR") and not _stash_wants_ram():
        return _mark_host_buffer(_file_host_buffer(numel, dtype, os.environ["UNSLOTH_GC_STASH_DIR"]))
"""



qsa_old_attn = """def sparse_gqa_attn(query, key, value, topk_idxs, softmax_scale, *, backend = None):
"""
qsa_new_attn = """def _qsa_sdpa_chunk():
    try:
        return max(0, int(os.environ.get("UNSLOTH_QSA_SDPA_CHUNK", "0") or 0))
    except ValueError:
        return 0


def _sdpa_chunk_attend(query, key, value, keys, mask, live, softmax_scale):
    groups = query.shape[1] // key.shape[1]
    k_u = key.index_select(2, keys)
    v_u = value.index_select(2, keys)
    if groups > 1:
        k_u = k_u.repeat_interleave(groups, dim = 1)
        v_u = v_u.repeat_interleave(groups, dim = 1)
    out = torch.nn.functional.scaled_dot_product_attention(query, k_u, v_u, attn_mask = mask, scale = softmax_scale)
    return out * live


def _sparse_gqa_sdpa_chunked(query, key, value, topk_idxs, softmax_scale, chunk):
    \"\"\"Exact sparse_gqa_attn on sm_70 without a T x T mask: per chunk of query rows, gather the union of their
    listed keys and run the dense SDPA kernel with a [rows, union] membership mask; each chunk is its own
    non-reentrant checkpoint under grad, so only one chunk's gathered K / V is alive.\"\"\"
    import torch.utils.checkpoint as checkpoint
    b, hq, s, dk = query.shape
    outs = []
    for bi in range(b):
        parts = []
        for q0 in range(0, s, chunk):
            q1 = min(s, q0 + chunk)
            rows = topk_idxs[bi, q0:q1].long()
            valid = rows >= 0
            keys = torch.unique(rows[valid])
            if keys.numel() == 0:
                keys = rows.new_zeros(1)
            pos = torch.searchsorted(keys, rows.clamp_min(0))
            pos = torch.where(valid, pos, keys.numel())
            mask = torch.zeros((q1 - q0, keys.numel() + 1), dtype = torch.bool, device = query.device)
            mask.scatter_(1, pos, True)
            mask = mask[:, :-1]
            has = valid.any(-1)
            mask[:, 0] |= ~has
            live = has.to(query.dtype)[None, None, :, None]
            args = (query[bi:bi + 1, :, q0:q1], key[bi:bi + 1], value[bi:bi + 1], keys, mask[None, None], live)
            if torch.is_grad_enabled():
                out = checkpoint.checkpoint(_sdpa_chunk_attend, *args, softmax_scale, use_reentrant = False)
            else:
                out = _sdpa_chunk_attend(*args, softmax_scale)
            parts.append(out)
        outs.append(torch.cat(parts, 2))
    return torch.cat(outs, 0).transpose(1, 2)


def sparse_gqa_attn(query, key, value, topk_idxs, softmax_scale, *, backend = None):
    if backend is None and _qsa_sdpa_chunk() and query.dim() == 4:
        return _sparse_gqa_sdpa_chunked(query, key, value, topk_idxs, softmax_scale, _qsa_sdpa_chunk())
"""
qsa_old_fast = """    if _forced_backend() is not None:
        return True
    groups = query.shape[1] // key.shape[1]
"""
qsa_new_fast = """    if _forced_backend() is not None or _qsa_sdpa_chunk():
        return True
    groups = query.shape[1] // key.shape[1]
"""


direct_old = """def _view_bytes_as(buffer, nbytes, dtype, shape):
"""
direct_new = """class _DirectStash:
    \"\"\"UNSLOTH_GC_STASH_DIRECT=1 (with UNSLOTH_GC_STASH_DIR): checkpoint inputs go GPU -> pinned bounce slot -> one
    O_DIRECT file per stash index, and back. One I/O thread does writes and reads in queue order, so a read of an index
    always follows its write; the backward queues a read-ahead of the next lower index. No page cache, no dirty pages,
    no msync; host RAM is the bounce slots only (UNSLOTH_GC_STASH_DIRECT_SLOTS, default 3, each the largest input).\"\"\"
    ALIGN = 4096

    def __init__(self):
        import queue
        self.dir = os.environ["UNSLOTH_GC_STASH_DIR"]
        os.makedirs(self.dir, exist_ok = True)
        self.nslots = max(2, int(os.environ.get("UNSLOTH_GC_STASH_DIRECT_SLOTS", "3") or 3))
        self.slots, self.bases, self.slot_bytes = [], [], 0
        self.free = queue.Queue()
        self.jobs = queue.Queue()
        self.fds, self.written, self.sizes, self.prefetched = {}, {}, {}, {}
        self.stats = collections.Counter()
        self.thread = threading.Thread(target = self._worker, name = "unsloth-gc-stash-io", daemon = True)
        self.thread.start()

    def _round(self, n):
        return -(-n // self.ALIGN) * self.ALIGN

    def _ensure(self, nbytes):
        if nbytes <= self.slot_bytes:
            return
        import time
        t = time.perf_counter()
        for k in list(self.prefetched):
            self._drop_prefetch(k)
        held = [self.free.get() for _ in range(len(self.slots))]
        del held
        self.slots, self.bases = [], []
        self.slot_bytes = self._round(nbytes)
        for i in range(self.nslots):
            base = torch.empty(self.slot_bytes + self.ALIGN, dtype = torch.uint8, pin_memory = True)
            off = (-base.data_ptr()) % self.ALIGN
            self.bases.append(base)
            self.slots.append(base[off : off + self.slot_bytes])
            self.free.put(i)
        self.stats["grow_s"] += time.perf_counter() - t

    def _fd(self, index):
        fd = self.fds.get(index)
        if fd is None:
            import tempfile
            fd0, name = tempfile.mkstemp(prefix = "unsloth_gc_direct_", dir = self.dir)
            try:
                flags = os.O_RDWR | getattr(os, "O_DIRECT", 0)
                try:
                    fd = os.open(name, flags)
                except OSError:
                    fd = os.open(name, os.O_RDWR)
            finally:
                os.close(fd0)
                os.unlink(name)
            self.fds[index] = fd
        return fd

    def _mv(self, slot, n):
        t = self.slots[slot]
        return memoryview((ctypes.c_char * n).from_address(t.data_ptr())).cast("B")

    def _worker(self):
        import time
        while True:
            job = self.jobs.get()
            kind = job[0]
            try:
                if kind == "w":
                    _, index, slot, n, event, done = job
                    event.synchronize()
                    t = time.perf_counter()
                    os.pwrite(self._fd(index), self._mv(slot, self._round(n)), 0)
                    self.stats["write_s"] += time.perf_counter() - t
                    self.stats["bytes_w"] += n
                    self.free.put(slot)
                    done.set()
                elif kind == "r":
                    _, index, slot, n, done = job
                    t = time.perf_counter()
                    os.preadv(self._fd(index), [self._mv(slot, self._round(n))], 0)
                    self.stats["read_s"] += time.perf_counter() - t
                    self.stats["bytes_r"] += n
                    done.set()
                elif kind == "rel":
                    _, slot, event = job
                    event.synchronize()
                    self.free.put(slot)
            except Exception as error:
                self.stats["errors"] += 1
                print(f"Unsloth: GC stash I/O failed: {error!r}")
                if kind in ("w", "r"):
                    if kind == "w":
                        self.free.put(job[2])
                    job[-1].set()

    def _drop_prefetch(self, index):
        entry = self.prefetched.pop(index, None)
        if entry is not None:
            slot, done = entry
            done.wait()
            self.free.put(slot)

    def _take_slot(self, keep = None):
        import time
        if self.free.empty():
            for k in list(self.prefetched):
                if k != keep:
                    self._drop_prefetch(k)
        t = time.perf_counter()
        slot = self.free.get()
        self.stats["wait_slot_s"] += time.perf_counter() - t
        return slot

    def save(self, index, arg, new_size, store_dtype, shape, stream):
        self._ensure(new_size)
        self._drop_prefetch(index)
        slot = self._take_slot()
        view = _view_bytes_as(self.slots[slot], new_size, store_dtype, shape)
        with torch_gpu_stream(stream):
            view.copy_(arg, non_blocking = True)
            event = torch.cuda.Event()
            event.record(stream)
        done = threading.Event()
        self.written[index] = done
        self.sizes[index] = new_size
        self.jobs.put(("w", index, slot, new_size, event, done))

    def _queue_read(self, index, slot):
        done = threading.Event()
        self.prefetched[index] = (slot, done)
        self.jobs.put(("r", index, slot, self.sizes[index], done))

    def load(self, index, buffer, new_size, store_dtype, shape, stream):
        import time
        if index in self.prefetched:
            self.stats["prefetch_hits"] += 1
        else:
            self._queue_read(index, self._take_slot(keep = index))
        slot, done = self.prefetched.pop(index)
        t = time.perf_counter()
        done.wait()
        self.stats["wait_read_s"] += time.perf_counter() - t
        view = _view_bytes_as(self.slots[slot], new_size, store_dtype, shape)
        with torch_gpu_stream(stream):
            buffer.copy_(view, non_blocking = True)
            event = torch.cuda.Event()
            event.record(stream)
        self.jobs.put(("rel", slot, event))
        self.read_ahead(index - 1)

    def read_ahead(self, index):
        if index in self.written and index not in self.prefetched and not self.free.empty():
            try:
                self._queue_read(index, self.free.get_nowait())
            except Exception:
                pass


_DIRECT_STASH = []


def _env_on(name):
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "on", "yes")


def _direct_stash():
    if not os.environ.get("UNSLOTH_GC_STASH_DIR") or not (_env_on("UNSLOTH_GC_STASH_DIRECT") or _env_on("UNSLOTH_GC_STASH_TIERED")):
        return None
    if not _DIRECT_STASH:
        _DIRECT_STASH.append(_DirectStash())
    return _DIRECT_STASH[0]


def _cgroup_ram():
    \"\"\"(limit, used net of inactive file cache) of the innermost cgroup with a memory limit, else psutil's view.\"\"\"
    try:
        with open("/proc/self/cgroup") as f:
            rel = f.read().strip().split("\\n")[0].split("::", 1)[-1]
        path = "/sys/fs/cgroup" + rel
        while path.startswith("/sys/fs/cgroup"):
            try:
                with open(path + "/memory.max") as f:
                    limit = f.read().strip()
            except OSError:
                limit = "max"
            if limit != "max":
                with open(path + "/memory.current") as f:
                    current = int(f.read())
                inactive = 0
                with open(path + "/memory.stat") as f:
                    for line in f:
                        if line.startswith("inactive_file "):
                            inactive = int(line.split()[1])
                return int(limit), current - inactive
            if path == "/sys/fs/cgroup":
                break
            path = path.rsplit("/", 1)[0]
    except Exception:
        pass
    import psutil
    vm = psutil.virtual_memory()
    return vm.total, vm.total - vm.available


class _StashTiers:
    \"\"\"UNSLOTH_GC_STASH_TIERED=1 (with UNSLOTH_GC_STASH_DIR): each forward places the checkpoint inputs on the V100,
    in pinned host RAM, or on the NVMe (O_DIRECT, _DirectStash), fastest tier for the LATEST checkpoints (the backward
    needs them first), the earliest ones spill. Budgets are measured at the first checkpoint of every forward:
    V100 = free (incl. cached) - UNSLOTH_GC_STASH_VRAM_WS x checkpoint bytes (backward working set, default 28, about
    0.4 GB per 1k tokens on Qwen4-35B-A3B) - UNSLOTH_GC_STASH_VRAM_MARGIN_GB (1.0); RAM = cgroup limit - used (net of
    inactive page cache) + pinned stash buffers already held - UNSLOTH_GC_STASH_RAM_MARGIN_GB (1.5). The checkpoint
    count comes from the previous forward (first forward: UNSLOTH_GC_STASH_EXPECTED, default 40); a tier that runs
    out mid-forward passes the rest down.\"\"\"

    def __init__(self):
        self.j, self.k_prev, self.new_forward = 0, None, True
        self.budget, self.used, self.where, self.tier = {}, {}, {}, None
        self.last, self.stats = {}, collections.Counter()

    def begin_backward(self):
        if not self.new_forward:
            self.k_prev = self.j
            self.last = {"count": self.j, **{k + "_gb": round(v / 2**30, 2) for k, v in self.used.items()},
                         **{"budget_" + k + "_gb": round(v / 2**30, 2) for k, v in self.budget.items()}}
        self.new_forward = True

    def _plan(self, device_index, nbytes):
        free, _ = torch.cuda.mem_get_info(device_index)
        cached = torch.cuda.memory_reserved(device_index) - torch.cuda.memory_allocated(device_index)
        ws = float(os.environ.get("UNSLOTH_GC_STASH_VRAM_WS", "28")) * nbytes
        vram = free + max(0, cached) - ws - float(os.environ.get("UNSLOTH_GC_STASH_VRAM_MARGIN_GB", "1.0")) * 2**30
        limit, used = _cgroup_ram()
        held = 0
        for b in CPU_BUFFERS:
            if b is not None and getattr(b, HOST_PINNED_ATTR, False):
                held += b.numel() * b.element_size()
        ram = limit - used + held - float(os.environ.get("UNSLOTH_GC_STASH_RAM_MARGIN_GB", "1.5")) * 2**30
        self.budget = {"vram": max(0, int(vram)), "ram": max(0, int(ram))}

    def decide(self, device_index, nbytes):
        if self.new_forward:
            self.new_forward = False
            self.j = 0
            self.used = {"vram": 0, "ram": 0, "disk": 0}
            self._plan(device_index, nbytes)
        j = self.j
        self.j += 1
        count = self.k_prev or int(os.environ.get("UNSLOTH_GC_STASH_EXPECTED", "40"))
        n_vram = self.budget["vram"] // max(1, nbytes)
        n_ram = self.budget["ram"] // max(1, nbytes)
        want = "vram" if j >= count - n_vram else "ram" if j >= count - n_vram - n_ram else "disk"
        order = ("vram", "ram", "disk")
        for tier in order[order.index(want):]:
            if tier == "disk" or self.used[tier] + nbytes <= self.budget[tier]:
                want = tier
                break
        self.used[want] += nbytes
        self.stats[want] += 1
        self.tier = want
        return want


_STASH_TIERS = []


def _stash_tiers():
    if not (_env_on("UNSLOTH_GC_STASH_TIERED") and os.environ.get("UNSLOTH_GC_STASH_DIR")):
        return None
    if not _STASH_TIERS:
        _STASH_TIERS.append(_StashTiers())
    return _STASH_TIERS[0]


def _stash_wants_ram():
    tiers = _stash_tiers()
    return tiers is not None and tiers.tier == "ram"


def _stash_keeps(device_index, nbytes):
    tiers = _stash_tiers()
    if tiers is None:
        return _keeps_on_device(device_index, nbytes)
    return tiers.decide(device_index, nbytes) == "vram"


def _stash_on_disk(index):
    tiers = _stash_tiers()
    if tiers is not None:
        return tiers.where.get(index) == "disk"
    return _direct_stash() is not None


def _view_bytes_as(buffer, nbytes, dtype, shape):
"""
save_old = """                        with torch_gpu_stream(EXTRA_STREAM):
                            # Only a pinned destination gives a genuinely async copy.
                            x.copy_(arg, non_blocking = host_is_pinned)
"""
save_new = """                        if _stash_on_disk(CPU_INDEX):
                            _direct_stash().save(CPU_INDEX, arg, new_size, store_dtype, shape, EXTRA_STREAM)
                        else:
                          with torch_gpu_stream(EXTRA_STREAM):
                            # Only a pinned destination gives a genuinely async copy.
                            x.copy_(arg, non_blocking = host_is_pinned)
"""
load_old = """                with torch_gpu_stream(EXTRA_STREAM):
                    buffer.copy_(x, non_blocking = host_is_pinned)
                    if use_prefetch: _copy_event(device_index, buffer_slot).record(EXTRA_STREAM)
"""
load_new = """                if _stash_on_disk(CPU_INDEX):
                    _direct_stash().load(CPU_INDEX, buffer, new_size, store_dtype, shape, EXTRA_STREAM)
                    if use_prefetch:
                        with torch_gpu_stream(EXTRA_STREAM):
                            _copy_event(device_index, buffer_slot).record(EXTRA_STREAM)
                else:
                  with torch_gpu_stream(EXTRA_STREAM):
                    buffer.copy_(x, non_blocking = host_is_pinned)
                    if use_prefetch: _copy_event(device_index, buffer_slot).record(EXTRA_STREAM)
                  if _stash_tiers() is not None and _stash_on_disk(CPU_INDEX - 1):
                    _direct_stash().read_ahead(CPU_INDEX - 1)
"""
keep_old = """                            not _keeps_on_device(arg.device.index, new_size):
"""
keep_new = """                            not _stash_keeps(arg.device.index, new_size):
"""
slot_old = """                        x = CPU_BUFFERS[CPU_INDEX]
                        shape = arg.shape
"""
slot_new = """                        x = CPU_BUFFERS[CPU_INDEX]
                        if _stash_tiers() is not None:
                            _stash_tiers().where[CPU_INDEX] = _stash_tiers().tier
                            if bool(getattr(x, HOST_PINNED_ATTR, False)) != (_stash_tiers().tier == "ram"):
                                with _no_inference_mode():
                                    x = _new_host_buffer(-(-new_size // x.element_size()), x.dtype)
                                CPU_BUFFERS[CPU_INDEX] = x
                        shape = arg.shape
"""
bwd_old = """        global BACKWARD_PASS
        BACKWARD_PASS = True
        global FIRST_PASS
        FIRST_PASS = False
"""
bwd_new = """        global BACKWARD_PASS
        BACKWARD_PASS = True
        if _stash_tiers() is not None:
            _stash_tiers().begin_backward()
        global FIRST_PASS
        FIRST_PASS = False
"""


def apply(path, edits):
    src = path.read_text()
    if all(n in src for _, n in edits):
        print("already applied:", path)
        return True
    for o, n in edits:
        if n in src:
            continue
        if src.count(o) != 1:
            print("pattern not found:", path)
            return False
        src = src.replace(o, n)
    write_unlinked(path, src)
    print("patched:", path)
    return True


rows_old = """    b, s, n = visible.shape
    count = visible.sum(-1)
    lo = visible.to(torch.int8).argmax(-1)
    hi = n - 1 - visible.flip(-1).to(torch.int8).argmax(-1)
"""
rows_new = """    b, s, n = visible.shape
    step = max(1, (1 << 27) // max(n, 1))
    parts = [(v.sum(-1, dtype = torch.int32), v.to(torch.int8).argmax(-1), n - 1 - v.flip(-1).to(torch.int8).argmax(-1))
             for v in (visible[:, r:r + step] for r in range(0, s, step))]
    count = torch.cat([p[0] for p in parts], 1)
    lo = torch.cat([p[1] for p in parts], 1)
    hi = torch.cat([p[2] for p in parts], 1)
"""
def _strip_older(text):
    """An older version of this edit: put the upstream function back first."""
    if new in text or "def _file_host_buffer" not in text:
        return text
    start = text.find("import ctypes\nimport ctypes.util\n_LIBC")
    for marker in ("_STASH_FDS = {}\n", "def _file_host_buffer("):
        if start < 0:
            start = text.find(marker)
    end = -1
    for tail in ("        return _mark_host_buffer(_file_host_buffer(numel, dtype, os.environ[\"UNSLOTH_GC_STASH_DIR\"]))\n",):
        end = text.find(tail, start)
    if start < 0 or end < 0:
        return text
    return text[:start] + old + text[end + len(tail):]


_text = path.read_text()
_fixed = _strip_older(_text)
if _fixed != _text:
    write_unlinked(path, _fixed)
ok = apply(path, [(old, new)])
ok = apply(path, [(direct_old, direct_new), (save_old, save_new), (load_old, load_new), (keep_old, keep_new),
                  (slot_old, slot_new), (bwd_old, bwd_new)]) and ok
ok = apply(path.parent / "sparse_attention.py", [(rows_old, rows_new), (qsa_old_attn, qsa_new_attn),
                                                  (qsa_old_fast, qsa_new_fast)]) and ok
sys.exit(0 if ok else 1)
