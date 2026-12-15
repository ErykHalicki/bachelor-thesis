"""scripts/weight_tags.py: content hashes of the served weights, a split GGUF over all its shards."""

import hashlib

from thesis.scripts.weight_tags import shards, tags


def test_tags_hash_every_shard_and_cache_by_size_and_mtime(tmp_path):
    a, b = tmp_path / "m-00001-of-00002.gguf", tmp_path / "m-00002-of-00002.gguf"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    mm, lora = tmp_path / "mm.gguf", tmp_path / "l.gguf"
    mm.write_bytes(b"mm")
    lora.write_bytes(b"lora")
    assert shards(a) == [a.resolve(), b.resolve()]
    cache = tmp_path / "cache.json"
    out = dict(t.split("=", 1) for t in tags(a, mm, [lora], 1024, cache_path=cache).split(","))
    sha = lambda data: hashlib.sha256(data).hexdigest()  # noqa: E731
    assert out["gguf"] == sha((sha(b"one") + sha(b"two")).encode())
    assert out["mmproj"] == sha(b"mm") and out["lora"] == sha(b"lora") and out["think"] == "1024"
    b.write_bytes(b"TWO, changed")
    again = dict(t.split("=", 1) for t in tags(a, mm, [], None, cache_path=cache).split(","))
    assert again["gguf"] != out["gguf"] and "lora" not in again
