# Interior HDRIs

More rooms for `src/thesis/envs/room_scene.py` (`--hdri MR_INT-004`, or `build(hdri=...)`; any unique
start of a file name under `assets/` works). Equirectangular Radiance `.hdr`, downsampled with OpenCV's
area filter from ~7k originals to 4096x2048, the same size as the Poly Haven room; mean radiance is unchanged.

| file | room |
| --- | --- |
| `MR_INT-001_NaturalStudio_NAD_4k.hdr` | studio corner, soft daylight (renders dim: try `--hdri-gain 1.5`) |
| `MR_INT-003_Kitchen_Pierre_4k.hdr` | kitchen with a dining table and windows |
| `MR_INT-004_BigWindowTree_Thea_4k.hdr` | living room, big window, art wall |
| `MR_INT-005_WhiteNeons_NAD_4k.hdr` | plain room under white neon lights (renders dim) |
| `MR_INT-006_LoftIndustrialWindow_Griffintown_4k.hdr` | loft with an industrial window, bright sun |
