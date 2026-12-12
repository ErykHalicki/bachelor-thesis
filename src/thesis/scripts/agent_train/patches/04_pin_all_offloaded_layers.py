"""Let BlockSwap page-lock every host-RAM layer.

BlockSwap pins the packed host arena only up to (free RAM - max(4 GiB, 15% RAM)), and on a host with swap it counts
the already-written arena as using that free RAM. Page-locking pages that are already resident costs no extra RAM, so
on eryk-pc (4 GiB swapfile, 26 GiB job cgroup) only 5-7 of 15 GiB got pinned and the rest was copied from pageable
memory at a fraction of PCIe speed.

After this patch:
  UNSLOTH_PIN_RESERVE_GB=<float>   replaces the max(4 GiB, 15%) host reserve.
  UNSLOTH_PIN_RESIDENT_ARENA=1     credits the written arena back to the pin budget even when the host has swap
                                   (the no-swap behaviour).
Both unset: upstream behaviour. Idempotent."""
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
path = pathlib.Path(spec.submodule_search_locations[0]) / "block_swap.py"
src = path.read_text()
edits = [
    ("def _host_reserve(total):\n",
     "def _host_reserve(total):\n"
     "    if os.environ.get(\"UNSLOTH_PIN_RESERVE_GB\"):\n"
     "        return int(float(os.environ[\"UNSLOTH_PIN_RESERVE_GB\"]) * (1 << 30))\n"),
]
old_swap = "        if not _host_swaps():\n"
new_swap = "        if not _host_swaps() or os.environ.get(\"UNSLOTH_PIN_RESIDENT_ARENA\", \"0\") == \"1\":\n"
bad = False
if "UNSLOTH_PIN_RESERVE_GB" in src and new_swap in src:
    print("already applied:", path)
    sys.exit(0)
for old, new in edits:
    if src.count(old) != 1:
        print("pattern not found:", old.strip(), path)
        bad = True
    else:
        src = src.replace(old, new)
if src.count(old_swap) != 2:
    print(f"expected 2 '{old_swap.strip()}' sites, found {src.count(old_swap)}:", path)
    bad = True
else:
    src = src.replace(old_swap, new_swap)
if bad:
    sys.exit(1)
write_unlinked(path, src)
print("patched:", path)
