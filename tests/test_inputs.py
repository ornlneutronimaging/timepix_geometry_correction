import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import shift

from timepix_geometry_correction.config import default_config_timepix1
from timepix_geometry_correction.correct import TimepixGeometryCorrection
from timepix_geometry_correction.loading import load_tiff_image

GAP_ERROR = r"514.*514.*2-pixel chip gap.*512.*512"


def test_uint16_preserves_interior_counts():
    image = np.zeros((512, 512), dtype=np.uint16)
    image[384, 384] = 100
    corrected = TimepixGeometryCorrection(raw_images=image).correct()
    assert corrected.dtype == np.float64
    assert corrected.sum() == pytest.approx(100, abs=1e-6)


@pytest.mark.parametrize("dtype", [np.uint16, np.int32, np.bool_, np.float16])
def test_correction_matches_float64(dtype):
    image = np.zeros((512, 512), dtype=dtype)
    image[128::256, 128::256] = 100
    expected = TimepixGeometryCorrection(raw_images=image.astype(np.float64)).correct()
    actual = TimepixGeometryCorrection(raw_images=image).correct()
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_shift_preserves_input_precision(dtype):
    image = np.zeros((512, 512), dtype=dtype)
    image[384, 384] = 100.25
    expected = shift(image[256:, 256:], shift=(2.3, 2.3), order=3)
    corrected = TimepixGeometryCorrection(raw_images=image).correct()
    assert corrected.dtype == np.float64
    np.testing.assert_array_equal(corrected[0, 259:, 259:], expected[3:, 3:])


@pytest.mark.parametrize("shape", [(514, 514), (2, 514, 514)])
def test_rejects_gapped_images_before_cleanup(shape):
    images = np.full(shape, np.nan)
    with pytest.raises(ValueError, match=GAP_ERROR):
        TimepixGeometryCorrection(raw_images=images).correct()
    assert np.isnan(images).all()


def test_checks_entire_batch_before_correction():
    first = np.full((512, 512), np.nan)
    with pytest.raises(ValueError, match=GAP_ERROR):
        TimepixGeometryCorrection(raw_images=[first, np.zeros((514, 514))]).correct()
    assert np.isnan(first).all()


def test_rejects_gapped_tiff(tmp_path):
    path = tmp_path / "gapped.tif"
    Image.fromarray(np.zeros((514, 514), dtype=np.uint16)).save(path)
    with pytest.raises(ValueError, match=GAP_ERROR):
        TimepixGeometryCorrection(images_path=path).correct()
    with pytest.raises(ValueError, match=GAP_ERROR):
        load_tiff_image(path)


def test_checks_all_tiff_sizes_before_correction(tmp_path, monkeypatch):
    paths = [tmp_path / "first.tif", tmp_path / "gapped.tif"]
    for path, size in zip(paths, (512, 514), strict=True):
        Image.new("L", (size, size)).save(path)
    corrector = TimepixGeometryCorrection(images_path=paths)
    monkeypatch.setattr(corrector, "apply_correction", lambda _: pytest.fail("Started correction"))
    with pytest.raises(ValueError, match=GAP_ERROR):
        corrector.correct()


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("apply_correction", ()),
        ("apply_shift_correction", (default_config_timepix1,)),
        ("apply_interpolation_correction", (default_config_timepix1,)),
        ("interpolate_vertical_chip2_chip1_gap", (256, 256, 1)),
        ("interpolate_horizontal_chip2_chip3_gap", (256, 256, 1)),
        ("interpolate_horizontal_chip1_chip4_gap", (256, 256, 1, 1)),
        ("interpolate_vertical_chip3_chip4_gap", (256, 256, 1, 1)),
        ("interpolate_corner_intersection", (256, 256, 1, 1)),
    ],
)
def test_direct_calls_reject_gap_before_processing(method, args):
    corrector = TimepixGeometryCorrection(raw_images=np.zeros((512, 512)))
    image = np.random.default_rng(42).random((514, 514))
    original = image.copy()
    with pytest.raises(ValueError, match=GAP_ERROR):
        getattr(corrector, method)(image, *args)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("shape", [(514, 512), (512, 514), (516, 516)])
def test_other_sizes_keep_warning(shape):
    with pytest.warns(UserWarning, match="non-512x512"):
        corrected = TimepixGeometryCorrection(raw_images=np.zeros(shape)).correct()
    assert corrected.shape == (1, *shape)
