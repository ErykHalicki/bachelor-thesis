"""Lets offload_layers keep host RAM layers on a SECOND GPU (e.g. an RTX 2060 beside a V100) as a VRAM cache.

unsloth_zoo.block_swap.BlockSwap.promote_host_to_vram(budgets) copies host RAM layers into spare card memory, but
only onto the card the layer computes on. With UNSLOTH_OFFLOAD_STORE_DEVICE=cuda:N set, it stores them on card N
instead; each fetch is then `slot.copy_(store_on_cuda_N)`, a device-to-device copy into the compute card's slot
(peer-to-peer if available, else staged by the driver), instead of a host->device copy from pinned or pageable RAM.
The host copy is kept (as upstream), so this saves bus time, not host RAM. Call it yourself after loading:
    os.environ["UNSLOTH_OFFLOAD_STORE_DEVICE"] = "cuda:1"
    model._unsloth_block_swap.promote_host_to_vram({torch.device("cuda:1"): bytes_budget})
Unset, behaviour is unchanged."""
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

path = pathlib.Path(importlib.util.find_spec("unsloth_zoo").submodule_search_locations[0]) / "block_swap.py"
old = "            d = card(next(iter(b.sizes)))\n            need = src.numel() * src.element_size()\n"
new = ("            d = card(os.environ.get(\"UNSLOTH_OFFLOAD_STORE_DEVICE\") or next(iter(b.sizes)))\n"
       "            need = src.numel() * src.element_size()\n")
src = path.read_text()
if new in src:
    print("already applied:", path)
elif src.count(old) == 1:
    write_unlinked(path, src.replace(old, new))
    print("patched:", path)
else:
    sys.exit(f"pattern not found: {path}")
