import numpy as np
from PIL import Image


def _validate_image_size(size):
    if size == (514, 514):
        raise ValueError("514x514 images include the 2-pixel chip gap. Expected a 512x512 image with the gap removed.")


def _validate_tiff_size(file_path):
    with Image.open(file_path) as img:
        _validate_image_size(img.size)


def load_tiff_image(file_path):
    """Load a detector image from a TIFF file.

    Parameters
    ----------
    file_path : str or path-like
        Path to the TIFF file.

    Returns
    -------
    numpy.ndarray
        Loaded image.

    Raises
    ------
    ValueError
        If the image is 514 × 514 and includes the chip gap.
    """
    with Image.open(file_path) as img:
        _validate_image_size(img.size)
        return np.array(img)
