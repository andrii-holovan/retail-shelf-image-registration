# Technical Approach

This document explains the algorithm choices behind `shelfstitch` and the trade-offs
made for a CPU-only proof of concept.

## Problem shape

A retail bay is essentially **planar** (products sit on a flat shelf face) and is
photographed from roughly the same distance, square-on. That planarity is the key
simplifying assumption: the mapping between two overlapping views of a flat scene is a
**homography** (a projective transform), so we can register with 2D homographies rather
than full 3D structure-from-motion. This is why a classical mosaicking pipeline — not
photogrammetry — is the right tool for the POC, and why the reconstruction is
data-efficient and fast.

## Pipeline stages

### 1. Feature detection (`features.py`)
Default **SIFT**: the most robust and repeatable descriptor for the fine, textured,
low-relief content of shelf packaging, and scale/rotation invariant for hand-held
capture. **ORB** (fast, binary) and **AKAZE** (binary, nonlinear scale space) are
selectable via `--detector`. A CLAHE pass before detection stabilises keypoints under
the per-capture brightness variation.

### 2. Pairwise matching + verification (`matching.py`)
k-NN matching with **Lowe's ratio test** (0.75) rejects ambiguous matches, then
**RANSAC homography** estimation keeps only geometrically-consistent inliers. Two
captures are considered to overlap only if they share ≥ N verified inliers. The inlier
count is a robust, self-calibrating overlap score.

### 3. Placement graph (`graph.py`)
Captures are nodes; verified pairs are weighted edges. This graph *is* the answer to
"where does each image belong". We take the **largest connected component** (dropping
blurry/duplicate/outlier frames automatically) and a **maximum-weight spanning tree**
over it. The tree's root — the highest total-inlier node — is the most central,
best-connected capture, which minimises how far transforms must be chained.

### 4. Global alignment (`registration.py`)
Homographies are composed along the spanning tree from the root, expressing every
capture in one reference frame. Chaining along strong edges keeps drift low. Measured
mean reprojection error on the synthetic demo is **~0.5 px — sub-pixel**.

> **Limitation & upgrade path.** Spanning-tree composition still accumulates small
> drift over long chains. The standard fix is **global bundle adjustment** — jointly
> refining all homographies to minimise total reprojection error (OpenCV
> `detail_BundleAdjusterReproj`, or Ceres / `pycolmap`). That is the first production
> upgrade and would tighten full-mosaic PSNR/SSIM further.

### 5. Warp & perspective correction (`warping.py`)
Projecting all image corners gives the union canvas; each capture is warped in with
`cv2.warpPerspective`, which removes inter-image perspective distortion. If a
fronto-parallel **overview** image is provided, `rectify_to_reference` estimates one
homography from the assembled mosaic to the overview and rectifies the whole composite
to a rectangular, planogram-ready geometry **without losing resolution** (the overview
defines geometry only; the composite is rendered at capture resolution).

### 6. Blending (`blending.py`)
Per-image, per-channel **gain compensation** first equalises exposure/white balance.
Then **multi-band (Laplacian-pyramid) blending** composites the warped captures:
low frequencies blend over a wide transition (hiding exposure seams), high frequencies
over a narrow one (avoiding ghosting). Weights come from the distance transform of each
coverage mask. A faster **feather** (weighted-average) blender is available and is used
as the overlap-averaging fusion step when super-resolving.

### 7. Multi-image super-resolution (`superres.py`, `sr_demo.py`)
Overlapping captures sample the shelf at slightly different sub-pixel offsets. Scaling
the homographies by the SR factor and warping every capture onto the enlarged grid is a
**shift-and-add** multi-frame super-resolution: overlaps average out noise and their
sub-pixel diversity recovers detail no single up-sampled frame holds. A final
high-frequency restoration (iterated unsharp, an approximation of iterative
back-projection) counteracts interpolation softening.

`srdemo` isolates this effect in a controlled experiment (many sub-pixel-shifted,
down-sampled frames of one region) and shows multi-frame fusion beating single-frame
bicubic upscaling in both PSNR/SSIM and visible sharpness.

> **Upgrade path.** True **iterative back-projection** with an estimated PSF, and
> **deep single-image SR** (Real-ESRGAN, PyTorch) applied after fusion, would push SR
> quality well beyond this classical baseline.

## Evaluation methodology (`metrics.py`)

Because the synthetic generator retains the ground-truth shelf, the composite is scored
objectively. The composite differs from ground truth in size, framing and residual
perspective, so we first register it onto the ground truth with a SIFT homography and
compute **PSNR and SSIM over the validly-covered region** only. We also report the
**mean RANSAC-inlier reprojection error** as a direct registration-accuracy metric.

The synthetic shelf is rendered photo-realistically — gradient-shaded packaging with
depth, hero graphics, labels, price tags, glossy highlights, drop shadows, 3D shelf
rails, global lighting/vignette, sensor grain and a mild camera-MTF blur — so it is a
representative, band-limited target rather than a pathologically high-frequency one.
On the demo bays this yields ~22 dB PSNR and ~0.90 SSIM with ~0.6 px reprojection
error. The multi-frame-vs-bicubic and sub-pixel-reprojection comparisons remain the
most meaningful signals regardless of absolute PSNR.

## Why these choices for a POC

- **Homography mosaicking over SfM/COLMAP**: the scene is planar; homographies are
  faster, need no calibration, and are robust with far fewer images.
- **Classical over deep learning**: runs anywhere on CPU, is fully interpretable, and
  needs no training data — ideal to demonstrate the approach. Deep SR and learned
  matching are documented as production add-ons.
- **Synthetic-with-ground-truth demo**: makes the POC self-contained *and* quantitative
  while the exact same code path serves real photo folders.

## Known limitations

- Residual drift on very long capture chains (→ bundle adjustment).
- Assumes an approximately planar shelf (→ photogrammetry for deep/angled shelves).
- Overview-based rectification needs a reasonably square-on overview to help.
- All-pairs matching is O(n²); fine for 20–40 images, prune with a coarse global
  descriptor or the overview for hundreds of images.
