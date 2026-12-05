"""Save a stack to a folder (TIF and CSV files) and load it back."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile

from imaging_server_kit.core.stack import Stack
from imaging_server_kit.types import Layer, layer_factory

MANIFEST = "stack.json"
MANIFEST_VERSION = 1

ARRAY_KINDS = {"image", "mask"}
OBJECT_KINDS = {"points", "tracks", "vectors", "boxes", "paths"}
SCALAR_KINDS = {"float", "int", "bool", "str", "choice"}

# Characters not allowed in file names on common file systems
_FORBIDDEN_CHARS = re.compile(r'[\\/:*?"<>|]')


# --- Column names ---


def _coord_columns(ndim: int) -> list[str]:
    """Names of the coordinate columns, e.g. `["y", "x"]` in 2D."""
    if ndim == 2:
        return ["y", "x"]
    if ndim == 3:
        return ["z", "y", "x"]
    return [f"axis-{i}" for i in range(ndim)]


def _object_columns(kind: str, ndim: int) -> list[str]:
    """Names of the CSV columns holding the data of an objects layer (feature columns excluded)."""
    if kind == "points":
        return _coord_columns(ndim)
    if kind == "tracks":
        # Data columns: [ID, T, (Z), Y, X]; `ndim` counts T and the spatial axes
        if ndim in (3, 4):
            return ["track_id", "t", *_coord_columns(ndim - 1)]
        return ["track_id", *_coord_columns(ndim)]
    if kind == "vectors":
        coords = _coord_columns(ndim)
        return [*coords, *[f"d{c}" for c in coords]]
    if kind == "boxes":
        return ["box_id", "vertex", *_coord_columns(ndim)]
    if kind == "paths":
        return ["path_id", "vertex", *_coord_columns(ndim)]
    raise ValueError(f"Not an objects layer: {kind}")


# --- Objects layers <-> DataFrames ---


def _object_frame(layer: Layer) -> tuple[pd.DataFrame, np.ndarray]:
    """Data of an objects layer as a DataFrame, and the object index of each row."""
    kind = layer.kind
    data = layer.data

    if kind == "paths":
        ndim = data[0].shape[-1] if len(data) else 2
        counts = [len(path) for path in data]
        coords = np.concatenate(data) if len(data) else np.zeros((0, ndim))
        object_idx = np.repeat(np.arange(len(data)), counts)
        vertex = np.concatenate([np.arange(n) for n in counts]) if counts else []
        values = np.column_stack([object_idx, vertex, coords])
    else:
        data = np.asarray(data)
        n = len(data)
        if kind == "boxes":
            ndim = data.shape[-1]
            n_vertices = data.shape[1]
            object_idx = np.repeat(np.arange(n), n_vertices)
            vertex = np.tile(np.arange(n_vertices), n)
            values = np.column_stack([object_idx, vertex, data.reshape((-1, ndim))])
        elif kind == "vectors":
            ndim = data.shape[-1]
            object_idx = np.arange(n)
            values = data.reshape((n, 2 * ndim))
        elif kind == "tracks":
            ndim = data.shape[1] - 1
            object_idx = np.arange(n)
            values = data
        else:  # points
            ndim = data.shape[1]
            object_idx = np.arange(n)
            values = data

    return pd.DataFrame(values, columns=_object_columns(kind, ndim)), object_idx


def _object_data(kind: str, coords: np.ndarray, dtype: str) -> Any:
    """Rebuild the data of an objects layer from its CSV data columns."""
    if kind == "paths":
        ids = coords[:, 0]
        _, starts = np.unique(ids, return_index=True)
        bounds = [*sorted(starts), len(coords)]
        return [
            coords[a:b, 2:].astype(dtype) for a, b in zip(bounds[:-1], bounds[1:])
        ]
    if kind == "boxes":
        ndim = coords.shape[1] - 2
        return coords[:, 2:].reshape((-1, 4, ndim)).astype(dtype)
    if kind == "vectors":
        ndim = coords.shape[1] // 2
        return coords.reshape((-1, 2, ndim)).astype(dtype)
    return coords.astype(dtype)


def _first_row_per_object(kind: str, df: pd.DataFrame, id_column: str) -> pd.DataFrame:
    """For boxes and paths (one row per vertex), keep the first row of each object."""
    if kind in ("boxes", "paths"):
        return df.drop_duplicates(subset=id_column, keep="first")
    return df


def _split_features(layer: Layer, n_rows: int, object_idx: np.ndarray) -> dict:
    """Feature columns (one value per CSV row) of an objects layer, if its features can be written to the CSV."""
    features = layer.meta.get("features") if layer.meta else None
    if not isinstance(features, dict) or not features:
        return {}
    n_objects = layer.n_objects
    columns = {}
    for key, values in features.items():
        values = np.asarray(values)
        if values.ndim != 1 or len(values) != n_objects:
            return {}  # Not one value per object: features stay in the manifest
        columns[str(key)] = values[object_idx] if n_rows else values[:0]
    return columns


# --- Meta ---


def _encode_meta(name: str, meta: dict) -> dict:
    """JSON-compatible copy of a layer's meta (values that cannot be encoded are dropped with a warning)."""
    from imaging_server_kit.remote.encoding import encode_value

    encoded = {}
    for key, value in meta.items():
        try:
            encoded[key] = encode_value(value, strict=True)
        except ValueError:
            warnings.warn(f"Layer `{name}`: meta key `{key}` cannot be saved and was dropped.")
    return encoded


def _decode_meta(meta: dict) -> dict:
    from imaging_server_kit.remote.encoding import decode_value

    meta = decode_value(meta)
    if meta.get("position") is not None:
        meta["position"] = tuple(meta["position"])
    return meta


# --- File names ---


def _file_stem(name: str, kind: str, used: set[str]) -> str:
    """A file name stem for the layer, unique (case-insensitive) among those already used."""
    stem = _FORBIDDEN_CHARS.sub("_", name).strip(" .") or kind
    original = stem
    idx = 1
    while stem.lower() in used or f"{stem}_features".lower() in used:
        stem = f"{original}-{idx:02d}"
        idx += 1
    used.add(stem.lower())
    return stem


# --- Save ---


def _prepare(layer: Layer, stem: str) -> tuple[dict, dict[str, Any]]:
    """Manifest entry of a layer, and the files to write (file name -> TIF array or CSV DataFrame)."""
    meta = dict(layer.meta) if layer.meta else {}
    entry: dict[str, Any] = {"name": layer.name, "kind": layer.kind}
    files: dict[str, Any] = {}

    if layer.data is None:
        entry["value"] = None

    elif layer.kind in ARRAY_KINDS:
        data = np.asarray(layer.data)  # e.g. Dask arrays are computed here
        entry["file"] = f"{stem}.tif"
        entry["dtype"] = data.dtype.str
        files[entry["file"]] = data

        features = meta.get("features")
        if layer.kind == "mask" and isinstance(features, dict) and features:
            try:
                files[f"{stem}_features.csv"] = pd.DataFrame(features)
                entry["features_file"] = f"{stem}_features.csv"
                meta.pop("features")
            except ValueError:
                pass  # Columns of different lengths: features stay in the manifest

    elif layer.kind in OBJECT_KINDS:
        df, object_idx = _object_frame(layer)
        entry["file"] = f"{stem}.csv"
        entry["columns"] = list(df.columns)
        entry["dtype"] = (
            np.asarray(layer.data[0]).dtype.str
            if layer.kind == "paths" and len(layer.data)
            else np.asarray(layer.data).dtype.str
        )
        feature_columns = _split_features(layer, len(df), object_idx)
        for key, values in feature_columns.items():
            df[key if key not in df.columns else f"feature_{key}"] = values
        if feature_columns:
            meta.pop("features")
        files[entry["file"]] = df

    else:  # Scalars
        entry["value"] = layer.data

    entry["meta"] = _encode_meta(layer.name, meta)
    if "value" in entry:
        from imaging_server_kit.remote.encoding import encode_value

        entry["value"] = encode_value(entry["value"])
    return entry, files


def save(stack: Stack, folder: str | Path, overwrite: bool = False) -> Path:
    """Save a stack to a folder.

    Images and masks are saved as TIF files, and points, tracks, vectors, boxes and
    paths as CSV files, named after the layers. Object features are added as extra CSV
    columns. A `stack.json` file records the order, type and metadata of the layers,
    and the values of numeric, boolean and string layers, so that
    [`load`][imaging_server_kit.load] can rebuild the stack. Notifications and progress
    layers are not saved.

    Parameters
    ----------
    stack : Stack
        The stack to save.
    folder : str or Path
        The folder to save to. It is created if needed.
    overwrite : bool, default=False
        Whether to overwrite existing files. Other files in the folder are never removed.

    Returns
    -------
    Path
        The folder.

    Raises
    ------
    FileExistsError
        If a file to write already exists and `overwrite` is `False`.
    """
    folder = Path(folder)

    entries = []
    files: dict[str, Any] = {}
    skipped = []
    used_stems = {Path(MANIFEST).stem}
    for layer in stack:
        if layer.kind not in ARRAY_KINDS | OBJECT_KINDS | SCALAR_KINDS:
            skipped.append(layer.name)
            continue
        entry, layer_files = _prepare(layer, _file_stem(layer.name, layer.kind, used_stems))
        entries.append(entry)
        files.update(layer_files)

    if skipped:
        warnings.warn(f"These layers were not saved (unsupported types): {skipped}")

    if not overwrite:
        existing = [f for f in [MANIFEST, *files] if (folder / f).exists()]
        if existing:
            raise FileExistsError(
                f"These files already exist in {folder}: {existing}. Use `overwrite=True` to replace them."
            )

    folder.mkdir(parents=True, exist_ok=True)
    for file_name, content in files.items():
        if isinstance(content, pd.DataFrame):
            content.to_csv(folder / file_name, index=False)
        else:
            tifffile.imwrite(folder / file_name, content)

    manifest = {"version": MANIFEST_VERSION, "layers": entries}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2))

    return folder


# --- Load ---


def _load_entry(folder: Path, entry: dict) -> Layer:
    kind = entry["kind"]
    meta = _decode_meta(entry.get("meta", {}))

    if "file" not in entry:
        from imaging_server_kit.remote.encoding import decode_value

        data = decode_value(entry.get("value"))

    elif kind in ARRAY_KINDS:
        data = tifffile.imread(folder / entry["file"]).astype(entry["dtype"], copy=False)
        if "features_file" in entry:
            meta["features"] = pd.read_csv(folder / entry["features_file"])

    else:
        df = pd.read_csv(folder / entry["file"])
        columns = entry["columns"]
        data = _object_data(kind, df[columns].to_numpy(), entry["dtype"])
        feature_columns = [c for c in df.columns if c not in columns]
        if feature_columns:
            meta["features"] = _first_row_per_object(kind, df, columns[0])[
                feature_columns
            ].reset_index(drop=True)

    return layer_factory(kind, name=entry["name"], data=data, meta=meta)


def _guess_coord_columns(df: pd.DataFrame) -> list[str]:
    """Coordinate columns of a CSV file without a manifest."""
    for candidate in (["z", "y", "x"], ["y", "x"]):
        if set(candidate) <= set(df.columns):
            return candidate
    axes = [c for c in df.columns if re.fullmatch(r"axis-\d+", str(c))]
    if axes:
        return sorted(axes, key=lambda c: int(c.split("-")[1]))
    return list(df.select_dtypes("number").columns)


def _load_files(folder: Path) -> list[Layer]:
    """Layers from a folder without a manifest: TIF files as images, CSV files as points."""
    layers: list[Layer] = []
    for path in sorted(folder.iterdir()):
        suffix = path.suffix.lower()
        if suffix in (".tif", ".tiff"):
            layers.append(layer_factory("image", name=path.stem, data=tifffile.imread(path)))
        elif suffix == ".csv":
            df = pd.read_csv(path)
            columns = _guess_coord_columns(df)
            features = [c for c in df.columns if c not in columns]
            meta = {"features": df[features]} if features else None
            layers.append(
                layer_factory(
                    "points", name=path.stem, data=df[columns].to_numpy(), meta=meta
                )
            )
    return layers


def load(folder: str | Path) -> Stack:
    """Load a stack from a folder.

    With a `stack.json` file (written by [`save`][imaging_server_kit.save]), the layers
    are rebuilt with their order, type and metadata. Without it, TIF files are loaded as
    images and CSV files as points (from the `z`, `y`, `x` or `axis-*` columns, or else all
    numeric columns; the other columns become features), named after the files. Other
    files are ignored.

    Parameters
    ----------
    folder : str or Path
        The folder to load.

    Returns
    -------
    Stack
        The loaded stack.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    manifest_path = folder / MANIFEST
    if not manifest_path.exists():
        return Stack(layers=_load_files(folder))

    manifest = json.loads(manifest_path.read_text())
    return Stack(layers=[_load_entry(folder, entry) for entry in manifest["layers"]])
