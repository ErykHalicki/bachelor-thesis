"""Download the Fast-FoundationStereo research checkpoints (utils/stereo.py's default matcher)
from NVIDIA's Google Drive folder into weights/fast_foundationstereo/<run>/, each a
model_best_bp2_serialize.pth with its cfg.yaml (the folder's ONNX exports, ~1 GB, are
skipped). The weights are under NVIDIA's
non-commercial research licence (external/fast-foundationstereo/LICENSE.txt).

    python src/thesis/scripts/fetch_stereo_weights.py            # all runs (23-36-37 is the default)
"""

import argparse
from pathlib import Path

FOLDER = "https://drive.google.com/drive/folders/1HuTt7UIp7gQsMiDvJwVuWmKpvFzIIMap"
REPO_ROOT = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "weights" / "fast_foundationstereo")
    args = ap.parse_args()

    import gdown

    args.out.mkdir(parents=True, exist_ok=True)
    files = gdown.download_folder(FOLDER, output=str(args.out), skip_download=True, quiet=True)
    if not files:
        raise SystemExit("listing failed; fetch the folder by hand from " + FOLDER)
    for f in files:
        rel = Path(f.local_path).relative_to(args.out)
        if rel.parts[0] == "onnx" or Path(f.local_path).exists():
            continue
        Path(f.local_path).parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=f.id, output=f.local_path, quiet=False)
    for ckpt in sorted(args.out.glob("*/model_best_bp2_serialize.pth")):
        print(ckpt.relative_to(REPO_ROOT) if ckpt.is_relative_to(REPO_ROOT) else ckpt)


if __name__ == "__main__":
    main()
