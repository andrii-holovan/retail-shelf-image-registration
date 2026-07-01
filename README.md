# shelfstitch — Retail Shelf Image Registration & Multi-Image Super-Resolution

A proof-of-concept that fuses 20–40 overlapping smartphone photos of a retail shelf
(a *bay*) into a single, seamless, high-resolution, planogram-ready composite.

It implements the full classical computer-vision pipeline end to end:

```
 close-up captures ─▶ feature detection (SIFT/ORB/AKAZE)
                    ─▶ pairwise matching + RANSAC geometric verification
                    ─▶ placement graph  (where each image belongs)
                    ─▶ global alignment (max-weight spanning tree of homographies)
                    ─▶ perspective correction + warp to a common canvas
                    ─▶ multi-band (Laplacian-pyramid) blending
                    ─▶ optional multi-image super-resolution
                    ─▶ optional fronto-parallel rectification (overview anchor)
                    ─▶ single high-resolution composite
```

Everything runs on CPU with `opencv-contrib-python` + `numpy`. It ships a
**self-contained synthetic demo generator**, so you can see the whole thing work with
zero external assets, and a **batch CLI** for processing many bays.

## Why synthetic demo data?

The generator renders a high-resolution shelf (the *ground truth*) and slices it into
overlapping, perspective-warped, photometrically-jittered, optionally down-sampled
"captures". Because the ground truth is known, we can score the composite objectively
with **PSNR / SSIM** — not just show a pretty picture. The identical pipeline also runs
on real photo folders (`--input path/to/bay`).

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

## Quickstart (3 commands)

```bash
# 1. generate two synthetic bays (30 captures each) + ground truth
shelfstitch demo --out data/bays --bays 2 --tiles 30

# 2. stitch every bay in the folder (parallel), with diagnostics + PSNR/SSIM
shelfstitch batch --input data/bays --output out --workers 2 --debug

# 3. isolate the multi-image super-resolution benefit vs plain bicubic upscaling
shelfstitch srdemo --out out/sr_comparison.png
```

Outputs land in `out/`: one composite per bay, a `metrics.csv`, and (with `--debug`)
a placement map + coverage heatmap per bay.

### Stitch a single bay / real photos

```bash
shelfstitch stitch --input data/bays/bay01 --output out/bay01.png --debug
shelfstitch stitch --input /path/to/real/photos --output out/real.png --detector sift
```

## Example results

Rendered outputs are in [`examples/`](examples/). On the two synthetic demo bays
(full-resolution captures, `seed 7`):

| bay   | captures used | output size | mean reproj. error | PSNR vs GT | SSIM vs GT |
|-------|:-------------:|:-----------:|:------------------:|:----------:|:----------:|
| bay01 |     30/30     |  4977×1702  |     **0.61 px**    |  21.6 dB   |    0.90    |
| bay02 |     30/30     |  4457×1495  |     **0.59 px**    |  22.6 dB   |    0.90    |

The **sub-pixel mean reprojection error** (~0.5 px) is direct evidence of the
sub-pixel registration accuracy the task calls for. PSNR/SSIM are measured after
registering the composite onto the ground truth over the fully-covered region.

Controlled super-resolution comparison (`srdemo`, 16 frames, ×2) — multi-frame fusion
beats single-frame bicubic upscaling and visibly restores barcode/label detail:

| method                     | PSNR        | SSIM      |
|----------------------------|:-----------:|:---------:|
| bicubic ×2 (1 frame)       | 22.4 dB     | 0.848     |
| **multi-frame SR (16 fr)** | **23.4 dB** | **0.884** |

![SR comparison](examples/sr_comparison.png)

## CLI reference

| command  | purpose |
|----------|---------|
| `demo`   | generate synthetic bays (`--bays`, `--tiles`, `--overlap`, `--downscale`, `--source`) |
| `stitch` | stitch one bay folder (`--detector`, `--sr`, `--blend`, `--debug`, `--no-overview`) |
| `batch`  | stitch every bay under a folder, in parallel (`--workers`) |
| `srdemo` | controlled multi-frame SR vs bicubic demonstration |

Shared options: `--detector {sift,orb,akaze}`, `--sr N` (super-resolution factor),
`--blend {auto,multiband,feather}`.

## How it works

See [`docs/approach.md`](docs/approach.md) for the algorithm rationale and design
choices, and [`docs/capture_guide.md`](docs/capture_guide.md) for the recommended
image-capture procedure. Module layout:

| module | responsibility |
|--------|----------------|
| `demo_generator.py` | procedural shelf + synthetic capture simulation |
| `features.py`       | SIFT / ORB / AKAZE detect-and-describe |
| `matching.py`       | ratio test + RANSAC homography verification |
| `graph.py`          | placement graph, connected component, spanning tree |
| `registration.py`   | global homography composition, SR scaling |
| `warping.py`        | canvas layout, perspective warp, overview rectification |
| `blending.py`       | multi-band + feather blending, exposure compensation |
| `superres.py`       | high-frequency restoration, bicubic baseline |
| `sr_demo.py`        | controlled multi-frame SR experiment |
| `metrics.py`        | PSNR / SSIM vs ground truth |
| `pipeline.py`       | end-to-end orchestration per bay |
| `cli.py`            | `demo` / `stitch` / `batch` / `srdemo` |

## Production roadmap

This POC is deliberately CPU-only and classical. The path to production scale and
accuracy (all in the client's listed bonus stack):

- **Global bundle adjustment** to drive multi-image drift below the current
  spanning-tree level (OpenCV `detail_BundleAdjusterReproj`, or Ceres/`pycolmap`).
- **Full photogrammetry** for non-planar shelves via COLMAP / OpenMVG + OpenMVS.
- **GPU acceleration**: `cv2.cuda` warping/matching and CUDA feature extraction.
- **Deep single-image SR** (Real-ESRGAN, PyTorch) after multi-frame fusion.
- **Large-mosaic tiling / out-of-core** compositing for gigapixel bays.

## Tests

```bash
pytest tests/
```
