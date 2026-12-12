"""Triton >= 3.x has no tensor-core (MMA v1) lowering for sm_70: tl.dot becomes FMA loops, and the tile sizes
fla's gated-delta-rule kernels use (64x64..128x128, written for MMA) blow the register budget. ptxas -O3 then
gives up and allocates only 32 registers with ~10-20 KB/thread of spills (stack). Two consequences on a V100:
  1. Speed: per-thread spill traffic. ptxas -O1 allocates 255 registers and spills ~2.5x less;
     chunk_gated_delta_rule at T=8192, H=32, fp16 on V100: fwd 163 -> 51 ms, fwd+bwd 325 -> 236 ms.
  2. Launch failures: local memory for the stack is reserved for every resident thread (80 SMs x 2048), i.e.
     >1.5 GB for one kernel, at first launch. With PyTorch's caching allocator holding the rest of the card,
     the launch fails with "Triton Error [CUDA]: out of memory" (seen in fla's autotuner and in the model).
Patch A (compiler.py): on capability 70 add "-O1" to ptxas unless PTXAS_OPTIONS is set or
  TRITON_SM70_PTXAS_O1=0. Other GPUs in the same process (e.g. a 2060, sm_75) are untouched.
Patch B (driver.py): a launch that fails with CUDA out of memory empties PyTorch's cache and retries once, so the
  driver can grow its local-memory pool.
Changes the Triton kernel cache key? No: ptx options are in the options hash, so -O1 cubins are cached separately."""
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

root = pathlib.Path(importlib.util.find_spec("triton").submodule_search_locations[0]) / "backends" / "nvidia"
edits = [
    (root / "compiler.py",
     "            # Add --regAllocOptLevel=2 to work around ptxas 13.x bug\n",
     "            if capability == 70 and not opt.ptx_options and os.environ.get(\"TRITON_SM70_PTXAS_O1\", \"1\") != \"0\":\n"
     "                ptx_extra_options += [\"-O1\"]\n"
     "            # Add --regAllocOptLevel=2 to work around ptxas 13.x bug\n"),
    (root / "driver.py",
     "        self.launch(gridX, gridY, gridZ, stream, function, self.launch_cooperative_grid, self.launch_pdl,\n"
     "                    kernel_metadata, launch_metadata, launch_enter_hook, launch_exit_hook, global_scratch,\n"
     "                    profile_scratch, self.arg_annotations, self.kernel_signature, kernel_args)\n",
     "        _launch_args = (gridX, gridY, gridZ, stream, function, self.launch_cooperative_grid, self.launch_pdl,\n"
     "                        kernel_metadata, launch_metadata, launch_enter_hook, launch_exit_hook, global_scratch,\n"
     "                        profile_scratch, self.arg_annotations, self.kernel_signature, kernel_args)\n"
     "        try:\n"
     "            self.launch(*_launch_args)\n"
     "        except RuntimeError as _e:\n"
     "            if \"out of memory\" not in str(_e):\n"
     "                raise\n"
     "            import torch as _torch\n"
     "            _torch.cuda.synchronize()\n"
     "            _torch.cuda.empty_cache()\n"
     "            self.launch(*_launch_args)\n"),
]
bad = False
for path, old, new in edits:
    src = path.read_text()
    if new in src:
        print("already applied:", path)
    elif src.count(old) == 1:
        write_unlinked(path, src.replace(old, new))
        print("patched:", path)
    else:
        print("pattern not found:", path)
        bad = True
src = (root / "compiler.py").read_text()
if "\nimport os\n" not in src and not src.startswith("import os\n"):
    write_unlinked(root / "compiler.py", "import os\n" + src)
sys.exit(1 if bad else 0)
