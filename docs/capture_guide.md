# Image Capture Guide — Retail Shelf Bays

The quality of the final composite is set at capture time. Registration and blending
can correct a lot, but they cannot invent detail that was never photographed or
recover from too little overlap. Follow this procedure for best results.

## Equipment & settings

- A modern smartphone camera is sufficient. Shoot at the **highest resolution**.
- **Lock exposure and focus** (tap-and-hold on most phones) before starting a bay so
  brightness and sharpness stay consistent across frames. This makes exposure
  compensation and seam blending far easier.
- Turn **HDR off** — it changes tone mapping frame to frame.
- Turn the **flash off**; rely on ambient store lighting.
- Disable any "beautify"/AI scene modes that alter geometry or sharpening.

## Framing & distance

- Hold the phone **parallel to the shelf face** (sensor plane parallel to the shelf),
  not angled. This minimises perspective distortion the pipeline has to remove.
- Keep a **consistent distance** from the shelf for every close-up (roughly one arm's
  length). Consistent scale improves feature matching.
- Fill the frame with product; avoid large empty/reflective areas that carry no
  features.

## Overlap & coverage (most important)

- Aim for **50–60 % overlap** between neighbouring photos, both horizontally and
  vertically. Every point on the shelf should appear in **at least 3 photos** —
  overlap is what enables sub-pixel alignment and multi-frame super-resolution.
- Use a **systematic serpentine (boustrophedon) sweep**: left→right along the top row,
  drop down, right→left along the next row, and so on. Predictable motion guarantees
  coverage and helps ordering.
- Do not leave gaps. A missing region cannot be reconstructed and will drop those
  captures from the mosaic.

## Overview shot (recommended)

- Take **one wider "overview" photo** of the whole bay, as square-on as possible.
- Name it `overview.jpg` (or any name ending in `_overview`) in the bay folder. The
  pipeline uses it to **rectify the composite to a fronto-parallel, rectangular,
  planogram-ready** result. It is optional but improves the output geometry.

## Motion & lighting hygiene

- **Avoid motion blur**: pause briefly on each shot; don't shoot while walking.
- Keep lighting even; avoid direct glare/specular highlights on glossy packaging
  (shift your angle slightly if a hotspot appears, but keep the phone parallel).
- Avoid shadows of yourself or the phone falling across the shelf.

## Folder layout for batch processing

```
bays/
├── bay01/
│   ├── overview.jpg        # optional fronto-parallel anchor
│   ├── IMG_0001.jpg        # 20–40 overlapping close-ups
│   ├── IMG_0002.jpg
│   └── ...
├── bay02/
│   └── ...
```

Then run:

```bash
shelfstitch batch --input bays --output out --workers 8
```

## Quick checklist

- [ ] Exposure & focus locked, HDR/flash off
- [ ] Phone parallel to shelf, consistent distance
- [ ] 50–60 % overlap, every point in ≥3 photos
- [ ] Serpentine sweep, no gaps
- [ ] One overview shot per bay
- [ ] No motion blur, no glare
