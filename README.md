[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/ornlneutronimaging/timepix_geometry_correction/main.svg)](https://results.pre-commit.ci/latest/github/ornlneutronimaging/timepix_geometry_correction/main)
[![PyPI version](https://badge.fury.io/py/timepix-geometry-correction.svg)](https://pypi.org/project/timepix-geometry-correction/)


## Getting Started

The following tool has been developed to perform chips correction on the timepix 1 and 3 detector at ORNL.

Use 512 × 512 images with the chip gap removed. Raw 514 × 514 images from
rustpix include the 2-pixel chip gap and raise `ValueError`. Remove the gap
before correction so the chip boundaries line up.

SciPy rounds shifted values for integer images and rejects `float16` input.
Integer, boolean and `float16` images are converted to `float64` before
shifting. Shifts on `float32` and `float64` images use the input precision.
Corrected images have dtype `float64`.
