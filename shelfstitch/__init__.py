"""shelfstitch — retail shelf image registration and multi-image super-resolution.

A proof-of-concept pipeline that fuses many overlapping close-up photos of a retail
shelf (a "bay") into a single high-resolution composite suitable for planogram review.

Public entry points:
    shelfstitch.pipeline.stitch_bay   — stitch one folder of images into a composite
    shelfstitch.demo_generator        — create self-contained synthetic demo bays
    shelfstitch.cli.main              — command-line interface (demo / stitch / batch)
"""

__version__ = "0.1.0"
