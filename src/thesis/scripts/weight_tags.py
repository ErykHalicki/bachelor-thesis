"""Print llama-server --tags naming the exact weights it serves, by content hash.

    python -m thesis.scripts.weight_tags --gguf <model.gguf> --mmproj <mmproj.gguf> [--lora <a.gguf>] [--think N]

prints e.g. `gguf=<sha256>,mmproj=<sha256>,mmproj_file=<name>,lora=<sha256>,think=1024`.
agent_servers.sbatch and agent_eval.sbatch pass it to llama-server, which reports it in
/v1/models; the agent clients record it with every episode (runner.server_identity), so an
episode names the weights that played it. A split GGUF (`-00001-of-0000N.gguf`) is hashed over
all its shards. Hashes are cached by path, size and mtime in ~/.cache/thesis/weight_hashes.json,
so a 20 GB model is read once.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

CACHE = Path.home() / ".cache" / "thesis" / "weight_hashes.json"


def shards(path):
    """The files a (possibly split) GGUF is made of, in order."""
    path = Path(path).expanduser().resolve()
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path]
    return [path.with_name(f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf") for i in range(1, int(m.group(2)) + 1)]


def file_sha256(path, cache):
    st = path.stat()
    key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
    if key not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        cache[key] = h.hexdigest()
    return cache[key]


def weights_sha256(path, cache):
    """sha256 of a GGUF; for a split one, of its shards' sha256s joined in order."""
    parts = [file_sha256(p, cache) for p in shards(path)]
    return parts[0] if len(parts) == 1 else hashlib.sha256("".join(parts).encode()).hexdigest()


def tags(gguf, mmproj=None, loras=(), think=None, cache_path=CACHE):
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    out = [f"gguf={weights_sha256(gguf, cache)}"]
    if mmproj:
        out += [f"mmproj={weights_sha256(mmproj, cache)}", f"mmproj_file={Path(mmproj).name}"]
    out += [f"lora={weights_sha256(lora, cache)}" for lora in loras]
    if think is not None:
        out.append(f"think={int(think)}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=0))
    if any("," in t for t in out):
        raise ValueError(f"a tag holds a comma: {out}")
    return ",".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gguf", required=True)
    p.add_argument("--mmproj")
    p.add_argument("--lora", action="append", default=[], help="an adapter, in --lora order (repeatable)")
    p.add_argument("--think", type=int)
    a = p.parse_args()
    print(tags(a.gguf, a.mmproj, a.lora, a.think))


if __name__ == "__main__":
    main()
