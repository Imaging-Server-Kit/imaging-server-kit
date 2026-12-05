import numpy as np
import pytest

pytest.importorskip("qubalab")
pytest.importorskip("geojson")
pytest.importorskip("shapely")

from shapely.geometry import shape

import imaging_server_kit as sk
from imaging_server_kit.gui.qupath_serverkit.qupath_bridge import _boxes2detections

BOX_COORDS = [
    [[2, 30], [2, 35], [5, 35], [5, 30]],
    [[10, 1], [10, 4], [12, 4], [12, 1]],
]


def test_boxes2detections_converts_each_box_to_a_rectangle():
    boxes = sk.Boxes(np.array(BOX_COORDS, dtype=float), position=(100, 200))

    detections = _boxes2detections(boxes)

    assert len(detections) == 2
    # x = col + 200, y = row + 100 (same convention as the sk.Mask conversion)
    assert shape(detections[0]["geometry"]).bounds == (230, 102, 235, 105)
    assert shape(detections[1]["geometry"]).bounds == (201, 110, 204, 112)


def test_boxes2detections_sets_one_class_per_box():
    boxes = sk.Boxes(
        np.array(BOX_COORDS, dtype=float),
        position=(100, 200),
        features={"class": ["cell", "dust"]},
    )

    detections = _boxes2detections(boxes)

    names = [f["properties"]["classification"]["name"] for f in detections]
    assert names == ["cell", "dust"]
