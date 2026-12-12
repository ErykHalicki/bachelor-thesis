"""Two meta-model builds in Unsloth run under accelerate's init_empty_weights only, which still runs each
nn.Embedding's torch.empty on CPU before moving it to meta. Qwen4's 20B-param PLE n-gram ("engram") table is a
40 GB fp16 (80 GB fp32) host allocation there, so on a box with less free RAM:
  - unsloth_zoo.device_map_planner.build_meta_model fails and offload_layers="auto" gives up sizing layers
    ("GGUF layer sizes could not be read") and tries to put every layer on the GPU;
  - unsloth.models.loader_utils.exclude_no_placement_params fails ("could not build ... on meta").
Adding torch.device("meta") to both contexts allocates nothing. Not sm_70 specific."""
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

edits = [
    ("unsloth_zoo", "device_map_planner.py",
     "    with init_empty_weights():\n        # `trust_remote_code` has to travel",
     "    import torch as _torch\n    with init_empty_weights(), _torch.device(\"meta\"):\n        # `trust_remote_code` has to travel"),
    ("unsloth", "models/loader_utils.py",
     "        with init_empty_weights():\n            meta = model_class._from_config(config)",
     "        with init_empty_weights(), torch.device(\"meta\"):\n            meta = model_class._from_config(config)"),
]
bad = False
for pkg, rel, old, new in edits:
    path = pathlib.Path(importlib.util.find_spec(pkg).submodule_search_locations[0]) / rel
    src = path.read_text()
    if new in src:
        print("already applied:", path)
    elif src.count(old) == 1:
        write_unlinked(path, src.replace(old, new))
        print("patched:", path)
    else:
        print("pattern not found:", path)
        bad = True
sys.exit(1 if bad else 0)
