"""Algorithm functions receive copies of their inputs (unless `copy_inputs=False`).

In-place changes made inside the function must not modify the caller's data.
"""

import numpy as np
import pytest

import imaging_server_kit as sk


def _zero_mask_algo(copy_inputs: bool = True) -> sk.Algorithm:
    @sk.algorithm(
        parameters={"mask": sk.Mask()}, tileable=True, copy_inputs=copy_inputs
    )
    def zero_mask(mask):
        mask[mask > 0] = 0
        return sk.Mask(mask)

    return zero_mask


@pytest.mark.parametrize("tiled", [False, True])
def test_input_not_modified(tiled):
    mask = np.ones((128, 128), dtype=np.uint8)
    result = _zero_mask_algo().run(mask, tiled=tiled, tile_size=64)

    assert mask.sum() == 128 * 128
    assert result.layers[-1].data.sum() == 0


def test_input_modified_when_copy_disabled():
    mask = np.ones((128, 128), dtype=np.uint8)
    _zero_mask_algo(copy_inputs=False).run(mask)

    assert mask.sum() == 0


def test_generator_input_not_modified():
    @sk.algorithm(parameters={"image": sk.Image()})
    def gen_algo(image):
        for _ in range(3):
            image += 1
            yield sk.Image(image.copy())

    image = np.zeros((32, 32), dtype=np.float32)
    gen_algo.run(image)

    assert image.sum() == 0


def test_points_input_not_modified():
    @sk.algorithm(parameters={"points": sk.Points()})
    def shift_points(points):
        points += 10
        return sk.Points(points)

    points = np.array([[1.0, 2.0], [3.0, 4.0]])
    original = points.copy()
    shift_points.run(points)

    np.testing.assert_array_equal(points, original)


def test_copy_inputs_property():
    algo = _zero_mask_algo()
    assert algo.copy_inputs is True

    algo.copy_inputs = False
    assert algo.copy_inputs is False

    with pytest.raises(TypeError):
        algo.copy_inputs = "no"
