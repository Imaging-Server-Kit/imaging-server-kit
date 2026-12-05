"""Tests of saving stacks to folders and loading them back (`sk.save`, `sk.load`)."""

import json

import numpy as np
import pandas as pd
import pytest
import tifffile

import imaging_server_kit as sk


def _round_trip(tmp_path, *layers) -> sk.Stack:
    sk.save(sk.Stack(list(layers)), tmp_path)
    return sk.load(tmp_path)


def test_save_writes_one_file_per_layer_and_a_manifest(tmp_path):
    stack = sk.Stack(
        [
            sk.Image(np.zeros((8, 8)), name="raw"),
            sk.Mask(np.ones((8, 8), dtype=np.uint16), name="nuclei"),
            sk.Points(np.array([[1.0, 2.0], [3.0, 4.0]]), name="cells"),
        ]
    )

    sk.save(stack, tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "cells.csv",
        "nuclei.tif",
        "raw.tif",
        "stack.json",
    ]
    assert list(pd.read_csv(tmp_path / "cells.csv").columns) == ["y", "x"]


def test_round_trip_keeps_order_names_kinds_and_data(tmp_path):
    image = np.random.default_rng(0).random((6, 7)).astype(np.float32)
    mask = np.arange(42, dtype=np.uint32).reshape(6, 7)
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    tracks = np.array([[0, 0, 1, 1], [0, 1, 2, 2], [1, 0, 5, 5]], dtype=float)
    vectors = np.array([[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [0.0, 1.0]]])
    boxes = np.array([[[0, 0], [0, 2], [2, 2], [2, 0]], [[3, 3], [3, 5], [5, 5], [5, 3]]], dtype=float)
    paths = [np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]), np.array([[5.0, 5.0], [6.0, 6.0]])]

    loaded = _round_trip(
        tmp_path,
        sk.Image(image, name="raw"),
        sk.Mask(mask, name="labels"),
        sk.Points(points, name="pts"),
        sk.Tracks(tracks, name="trk"),
        sk.Vectors(vectors, name="vec"),
        sk.Boxes(boxes, name="box"),
        sk.Paths(paths, name="pth"),
    )

    assert [(l.name, l.kind) for l in loaded] == [
        ("raw", "image"),
        ("labels", "mask"),
        ("pts", "points"),
        ("trk", "tracks"),
        ("vec", "vectors"),
        ("box", "boxes"),
        ("pth", "paths"),
    ]
    for expected, layer in zip([image, mask, points, tracks, vectors, boxes], loaded):
        np.testing.assert_array_equal(layer.data, expected)
        assert layer.data.dtype == expected.dtype
    for expected, path in zip(paths, loaded.read("pth").data):
        np.testing.assert_array_equal(path, expected)


def test_round_trip_keeps_position_and_display_meta(tmp_path):
    loaded = _round_trip(
        tmp_path, sk.Image(np.zeros((4, 4)), name="raw", position=(10, 20), colormap="viridis")
    )

    layer = loaded.read("raw")
    assert layer.position == (10, 20)
    assert layer.meta["colormap"] == "viridis"


def test_object_features_are_csv_columns(tmp_path):
    points = sk.Points(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        name="cells",
        features={"area": [10, 20], "label": ["a", "b"]},
    )
    boxes = sk.Boxes(
        np.array([[[0, 0], [0, 2], [2, 2], [2, 0]]], dtype=float), name="box", features={"score": [0.9]}
    )

    loaded = _round_trip(tmp_path, points, boxes)

    assert list(pd.read_csv(tmp_path / "cells.csv").columns) == ["y", "x", "area", "label"]
    np.testing.assert_array_equal(loaded.read("cells").meta["features"]["area"], [10, 20])
    np.testing.assert_array_equal(loaded.read("cells").meta["features"]["label"], ["a", "b"])
    np.testing.assert_array_equal(loaded.read("box").meta["features"]["score"], [0.9])


def test_mask_features_are_saved_in_a_separate_csv(tmp_path):
    mask = sk.Mask(
        np.array([[0, 1], [2, 2]], dtype=np.uint8),
        name="nuclei",
        features={"label": [1, 2], "area": [1, 2]},
    )

    loaded = _round_trip(tmp_path, mask)

    assert (tmp_path / "nuclei_features.csv").exists()
    np.testing.assert_array_equal(loaded.read("nuclei").meta["features"]["area"], [1, 2])


def test_scalars_are_stored_in_the_manifest(tmp_path):
    loaded = _round_trip(
        tmp_path,
        sk.Float(0.5, name="threshold"),
        sk.Integer(3, name="count"),
        sk.Bool(True, name="flag"),
        sk.String("hello", name="text"),
    )

    assert [l.data for l in loaded] == [0.5, 3, True, "hello"]
    assert [p.name for p in tmp_path.iterdir()] == ["stack.json"]


def test_unsupported_layers_are_skipped_with_a_warning(tmp_path):
    stack = sk.Stack([sk.Image(np.zeros((4, 4))), sk.Notification("done")])

    with pytest.warns(UserWarning, match="not saved"):
        sk.save(stack, tmp_path)

    assert [l.kind for l in sk.load(tmp_path)] == ["image"]


def test_existing_files_are_not_overwritten_by_default(tmp_path):
    stack = sk.Stack([sk.Image(np.zeros((4, 4)), name="raw")])
    sk.save(stack, tmp_path)

    with pytest.raises(FileExistsError):
        sk.save(stack, tmp_path)

    stack.read("raw").data = np.ones((4, 4))
    sk.save(stack, tmp_path, overwrite=True)
    np.testing.assert_array_equal(sk.load(tmp_path).read("raw").data, np.ones((4, 4)))


def test_layer_names_are_sanitized_in_file_names(tmp_path):
    stack = sk.Stack([sk.Image(np.zeros((4, 4)), name="a/b"), sk.Image(np.ones((4, 4)), name="a:b")])

    sk.save(stack, tmp_path)

    assert {"a_b.tif", "a_b-01.tif"} <= {p.name for p in tmp_path.iterdir()}
    assert [l.name for l in sk.load(tmp_path)] == ["a/b", "a:b"]


def test_manifest_is_plain_json(tmp_path):
    sk.save(sk.Stack([sk.Points(np.zeros((1, 2)), name="p")]), tmp_path)

    manifest = json.loads((tmp_path / "stack.json").read_text())

    assert manifest["layers"][0]["file"] == "p.csv"
    assert manifest["layers"][0]["kind"] == "points"


def test_load_folder_without_manifest(tmp_path):
    tifffile.imwrite(tmp_path / "raw.tif", np.zeros((4, 4), dtype=np.uint8))
    pd.DataFrame({"y": [1.0, 2.0], "x": [3.0, 4.0], "area": [5, 6]}).to_csv(
        tmp_path / "cells.csv", index=False
    )
    (tmp_path / "notes.txt").write_text("ignored")

    loaded = sk.load(tmp_path)

    assert [(l.name, l.kind) for l in loaded] == [("cells", "points"), ("raw", "image")]
    np.testing.assert_array_equal(loaded.read("cells").data, [[1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_array_equal(loaded.read("cells").meta["features"]["area"], [5, 6])


def test_load_missing_folder_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        sk.load(tmp_path / "missing")
