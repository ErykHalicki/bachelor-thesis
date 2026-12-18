"""Download Poly Haven HDRIs (4k .hdr), models (2k glTF) and textures (1k diffuse .jpg) into
assets/polyhaven, as room_scene reads them.

    python src/thesis/scripts/sim/fetch_polyhaven.py --hdri photo_studio_loft_hall \
        --models wooden_table_02 wooden_bowl_01 food_apple_01 lemon potted_plant_01
    python src/thesis/scripts/sim/fetch_polyhaven.py --textures plywood marble_01   # table tops

Everything on Poly Haven is CC0. Files already on disk are kept.
"""

import argparse
import json
import urllib.request
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[4] / "assets/polyhaven"
HEADERS = {"User-Agent": "polyhaven-fetch/1.0"}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)).read()


def save(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(get(url))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hdri", nargs="*", default=[])
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--textures", nargs="*", default=[])
    args = parser.parse_args()
    for name in args.hdri:
        f = json.loads(get(f"https://api.polyhaven.com/files/{name}"))["hdri"]["4k"]["hdr"]
        save(f["url"], ASSETS / f"hdri/{name}_4k.hdr")
        print(f"hdri/{name}_4k.hdr")
    for name in args.models:
        g = json.loads(get(f"https://api.polyhaven.com/files/{name}"))["gltf"]["2k"]["gltf"]
        save(g["url"], ASSETS / f"models/{name}/{name}.gltf")
        for rel, inc in g.get("include", {}).items():
            save(inc["url"], ASSETS / f"models/{name}/{rel}")
        print(f"models/{name}/ ({len(g.get('include', {}))} files)")
    for name in args.textures:
        files = json.loads(get(f"https://api.polyhaven.com/files/{name}"))
        # a texture with colour variants has col_1, col_2, ... in place of Diffuse
        f = (files.get("Diffuse") or files["col_1"])["1k"]["jpg"]
        save(f["url"], ASSETS / f"textures/{name}_diff_1k.jpg")
        print(f"textures/{name}_diff_1k.jpg")


if __name__ == "__main__":
    main()
