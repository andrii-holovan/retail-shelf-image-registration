"""Command-line interface: ``demo``, ``stitch`` and ``batch`` sub-commands.

    shelfstitch demo   --out bays/ --bays 2 --tiles 30
    shelfstitch stitch --input bays/bay01 --output out/bay01.png --sr 2 --debug
    shelfstitch batch  --input bays/ --output out/ --workers 8 --sr 2
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .demo_generator import CaptureSpec, generate_demo_set
from .io_utils import LOG, imread, imwrite, load_bay, discover_bays
from .pipeline import save_diagnostics, stitch_bay


# --------------------------------------------------------------------------- demo
def _cmd_demo(args: argparse.Namespace) -> int:
    source = imread(args.source) if args.source else None
    spec = CaptureSpec(n_tiles=args.tiles, overlap=args.overlap,
                       capture_downscale=args.downscale)
    if source is not None:
        # single user-sourced bay
        from .demo_generator import generate_demo_bay
        generate_demo_bay(Path(args.out) / "bay01", spec=spec, source=source,
                          seed=args.seed)
    else:
        generate_demo_set(Path(args.out), n_bays=args.bays, spec=spec, seed=args.seed)
    LOG.info("Demo data written to %s", args.out)
    return 0


def _cmd_srdemo(args: argparse.Namespace) -> int:
    from .sr_demo import run_sr_demo
    run_sr_demo(Path(args.out), frames=args.frames, scale=args.scale, seed=args.seed)
    return 0


# ------------------------------------------------------------------- stitch/batch
@dataclass
class BayJob:
    bay_dir: Path
    out_path: Path
    detector: str
    sr: float
    blend: str
    debug: bool
    use_overview: bool
    evaluate: bool


@dataclass
class BayReport:
    name: str
    used: int
    total: int
    canvas: str
    seconds: float
    reproj: float = 0.0
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    error: Optional[str] = None


def _run_job(job: BayJob) -> BayReport:
    try:
        bay = load_bay(job.bay_dir)
        result = stitch_bay(bay, detector=job.detector, sr=job.sr,
                            blend_method=job.blend, use_overview=job.use_overview)
        imwrite(job.out_path, result.composite)

        report = BayReport(
            name=bay.name, used=result.num_used, total=result.num_captures,
            canvas=f"{result.canvas_size[0]}x{result.canvas_size[1]}",
            seconds=round(result.elapsed_s, 1), reproj=round(result.reproj_px, 2))

        if job.debug:
            save_diagnostics(result, job.out_path.parent / f"{bay.name}_debug")

        gt_path = job.bay_dir / "ground_truth.png"
        if job.evaluate and gt_path.exists():
            from .metrics import evaluate
            scores = evaluate(result.composite, imread(gt_path))
            report.psnr, report.ssim = round(scores.psnr, 2), round(scores.ssim, 4)
            LOG.info("Bay '%s' quality vs ground truth: %s", bay.name, scores)
        return report
    except Exception as exc:  # keep batch going if one bay fails
        LOG.error("Bay '%s' failed: %s", job.bay_dir.name, exc)
        return BayReport(name=job.bay_dir.name, used=0, total=0, canvas="-",
                         seconds=0.0, error=str(exc))


def _cmd_stitch(args: argparse.Namespace) -> int:
    job = BayJob(bay_dir=Path(args.input), out_path=Path(args.output),
                 detector=args.detector, sr=args.sr, blend=args.blend,
                 debug=args.debug, use_overview=not args.no_overview,
                 evaluate=not args.no_eval)
    report = _run_job(job)
    if report.error:
        return 1
    _print_table([report])
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    bays = discover_bays(args.input)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = [BayJob(bay_dir=b, out_path=out_root / f"{b.name}.png",
                   detector=args.detector, sr=args.sr, blend=args.blend,
                   debug=args.debug, use_overview=not args.no_overview,
                   evaluate=not args.no_eval) for b in bays]
    LOG.info("Batch: %d bay(s), %d worker(s)", len(jobs), args.workers)

    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            reports = list(ex.map(_run_job, jobs))
    else:
        reports = [_run_job(j) for j in jobs]

    _print_table(reports)
    _write_csv(out_root / "metrics.csv", reports)
    return 0 if all(r.error is None for r in reports) else 1


# ------------------------------------------------------------------------ output
def _print_table(reports: List[BayReport]) -> None:
    print("\n{:<12} {:>7} {:>13} {:>7} {:>8} {:>8} {:>7}".format(
        "bay", "used", "output", "sec", "reproj", "PSNR", "SSIM"))
    print("-" * 66)
    for r in reports:
        if r.error:
            print(f"{r.name:<12} {'FAILED':>7}  {r.error[:40]}")
            continue
        psnr = f"{r.psnr:.2f}" if r.psnr is not None else "-"
        ssim = f"{r.ssim:.4f}" if r.ssim is not None else "-"
        print("{:<12} {:>7} {:>13} {:>7.1f} {:>7.2f}px {:>8} {:>7}".format(
            r.name, f"{r.used}/{r.total}", r.canvas, r.seconds, r.reproj, psnr, ssim))
    print()


def _write_csv(path: Path, reports: List[BayReport]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bay", "used", "total", "output", "seconds", "reproj_px",
                    "psnr", "ssim", "error"])
        for r in reports:
            w.writerow([r.name, r.used, r.total, r.canvas, r.seconds, r.reproj,
                        r.psnr, r.ssim, r.error or ""])
    LOG.info("Wrote summary %s", path)


# ------------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="shelfstitch",
        description="Retail shelf image registration and multi-image super-resolution.")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="generate self-contained synthetic demo bays")
    d.add_argument("--out", required=True, help="output folder for the demo bays")
    d.add_argument("--bays", type=int, default=2, help="number of synthetic bays")
    d.add_argument("--tiles", type=int, default=30, help="captures per bay (20-40)")
    d.add_argument("--overlap", type=float, default=0.5, help="neighbour overlap fraction")
    d.add_argument("--downscale", type=float, default=1.0,
                   help="how far below ground truth each capture is sampled (>1 for SR eval)")
    d.add_argument("--source", default=None, help="optional real image to slice instead")
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=_cmd_demo)

    sd = sub.add_parser("srdemo",
                        help="controlled multi-frame super-resolution vs bicubic demo")
    sd.add_argument("--out", required=True, help="output side-by-side comparison image")
    sd.add_argument("--frames", type=int, default=12, help="number of low-res frames")
    sd.add_argument("--scale", type=int, default=2, help="super-resolution factor")
    sd.add_argument("--seed", type=int, default=3)
    sd.set_defaults(func=_cmd_srdemo)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--detector", default="sift", choices=["sift", "orb", "akaze"])
    common.add_argument("--sr", type=float, default=1.0,
                        help="super-resolution scale factor (e.g. 2)")
    common.add_argument("--blend", default="auto",
                        choices=["auto", "multiband", "feather"])
    common.add_argument("--debug", action="store_true",
                        help="write placement map + coverage heatmap")
    common.add_argument("--no-overview", action="store_true",
                        help="ignore any overview.* anchor image")
    common.add_argument("--no-eval", action="store_true",
                        help="skip PSNR/SSIM even if ground_truth.png exists")

    s = sub.add_parser("stitch", parents=[common], help="stitch one bay folder")
    s.add_argument("--input", required=True, help="bay folder of overlapping images")
    s.add_argument("--output", required=True, help="output composite image path")
    s.set_defaults(func=_cmd_stitch)

    b = sub.add_parser("batch", parents=[common], help="stitch every bay under a folder")
    b.add_argument("--input", required=True, help="parent folder of bay sub-folders")
    b.add_argument("--output", required=True, help="output folder for composites")
    b.add_argument("--workers", type=int, default=4, help="parallel bay workers")
    b.set_defaults(func=_cmd_batch)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
