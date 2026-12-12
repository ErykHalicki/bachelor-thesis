"""Send gated-delta (GDN, linear attention) chunk kernels on sm_70 (V100) to unsloth_zoo's torch chunked path.

Triton 3.8 has no tensor-core lowering for tl.dot on sm_70, so fla's chunk_gated_delta_rule kernels run on CUDA-core
FMA: 42-45% of all GPU time of a V100 training step at 4096-8192 tokens (torch.profiler, Qwen4-35B-A3B). Unsloth
already ships a torch implementation (unsloth_zoo/gdn_torch_chunk.py: batched cuBLAS matmuls plus one sequential
scan op) but enables it only on sm_75 T4/RTX parts. This patch lets sm_70 take the same path.

Opt-in: UNSLOTH_GDN_SM70_TORCH=1 enables it (UNSLOTH_GDN_SM75_TORCH=0 still turns the whole path off).

The torch path keeps ~0.5 GB per 1k tokens of intermediates per call and upstream falls back to fla above half the
free VRAM. This patch also splits a long call into UNSLOTH_GDN_TORCH_SEGMENT-token segments (default 2048 when
UNSLOTH_GDN_SM70_TORCH=1, else 0 = off) chained by the recurrent state, each under its own non-reentrant checkpoint
when grad is on. Exact (rel L2 vs fla 6-8e-4 like the unsegmented path), costs one extra GDN forward, and bounds the
transient: 2.26 GB at 32k tokens vs 3.77 GB for fla, still 2.4x faster fwd+bwd than fla. Segmented calls skip the
free-memory budget check. No-op on machines without an sm_70 GPU (unless UNSLOTH_GDN_TORCH_SEGMENT is set). Idempotent."""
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
path = pathlib.Path(spec.submodule_search_locations[0]) / "temporary_patches" / "fla_vendor.py"
src = path.read_text()
edits = [
    ("""                    if cap == (7, 5) and not _SM75_TENSOR_CORE_NAME.search(torch.cuda.get_device_name(i) or ""):
                        cap = ("sm75 without tensor cores",)
""", """                    if cap == (7, 5) and not _SM75_TENSOR_CORE_NAME.search(torch.cuda.get_device_name(i) or ""):
                        cap = ("sm75 without tensor cores",)
                    if cap == (7, 0) and os.environ.get("UNSLOTH_GDN_SM70_TORCH", "0").strip().lower() in ("1", "true", "on", "yes"):
                        cap = (7, 5)
"""),
    ("""def _sm75_torch_chunk_gated_delta_rule(
""", """def _gdn_segment():
    value = os.environ.get("UNSLOTH_GDN_TORCH_SEGMENT", "").strip()
    if not value:
        on = os.environ.get("UNSLOTH_GDN_SM70_TORCH", "0").strip().lower() in ("1", "true", "on", "yes")
        return 2048 if on else 0
    try:
        return max(0, int(value))
    except ValueError:
        return 0


def _segmented_torch_gdr(torch_gdr, q, k, v, g, beta, scale, initial_state, output_final_state,
                         use_qk_l2norm_in_kernel, cu_seqlens):
    import torch
    seg = _gdn_segment()
    T = q.shape[1]
    if not seg or T <= seg or cu_seqlens is not None:
        return torch_gdr(q, k, v, g, beta, scale = scale, initial_state = initial_state,
                         output_final_state = output_final_state,
                         use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel, cu_seqlens = cu_seqlens)

    def run(q_, k_, v_, g_, b_, st):
        return torch_gdr(q_, k_, v_, g_, b_, scale = scale, initial_state = st, output_final_state = True,
                         use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel)

    @torch.compiler.disable
    def segmented():
        import torch.utils.checkpoint as checkpoint
        grad = torch.is_grad_enabled()
        outs, state = [], initial_state
        for s in range(0, T, seg):
            sl = slice(s, min(T, s + seg))
            args = (q[:, sl], k[:, sl], v[:, sl], g[:, sl], beta[:, sl], state)
            if grad:
                o, state = checkpoint.checkpoint(run, *args, use_reentrant = False)
            else:
                o, state = run(*args)
            outs.append(o)
        return torch.cat(outs, 1), (state if output_final_state else None)

    return segmented()


def _sm75_torch_chunk_gated_delta_rule(
"""),
    ("""    o, final_state = torch_chunk_gated_delta_rule(
        q, k, v, g, beta, scale = scale, initial_state = initial_state,
        output_final_state = output_final_state, use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel,
        cu_seqlens = cu_seqlens,
    )
""", """    o, final_state = _segmented_torch_gdr(
        torch_chunk_gated_delta_rule, q, k, v, g, beta, scale, initial_state, output_final_state,
        use_qk_l2norm_in_kernel, cu_seqlens,
    )
"""),
    ("""    per =_SM75_BYTES_PER_TOKEN_HEAD["float16" if q.dtype == torch.float16 else "other"]
    return q.shape[0] * q.shape[1] * v.shape[2] * per > _sm75_budget(index)
""", """    per =_SM75_BYTES_PER_TOKEN_HEAD["float16" if q.dtype == torch.float16 else "other"]
    tokens = min(q.shape[1], _gdn_segment()) if _gdn_segment() else q.shape[1]
    return q.shape[0] * tokens * v.shape[2] * per > _sm75_budget(index)
"""),
]
changed = False
for old, new in edits:
    if new in src:
        continue
    if old in src and src.count(old) == 1:
        src = src.replace(old, new)
        changed = True
        continue
    if "if cap == (7, 0)" in src and "UNSLOTH_GDN_SM70_TORCH" in old and "cap = (7, 5)" in old:
        continue
    print("pattern not found:", path, old.splitlines()[0])
    sys.exit(1)
if not changed:
    print("already applied:", path)
    sys.exit(0)
write_unlinked(path, src)
print("patched:", path)
