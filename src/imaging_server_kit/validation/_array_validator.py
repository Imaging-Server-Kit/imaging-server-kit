import numpy as np

from imaging_server_kit.types import Layer


def _is_array_like(data) -> bool:
    """Numpy arrays, and lazy arrays that can be sliced and converted to Numpy (Dask, Zarr...)."""
    if isinstance(data, np.ndarray):
        return True
    return all(hasattr(data, attr) for attr in ("shape", "dtype", "__getitem__", "__array__"))


def validate_array(layer: Layer, label: str) -> None:
    """Checks shared by array layers (Image, Mask): a non-empty array with an accepted dimensionality.

    Lazy arrays (Dask, Zarr...) are accepted: they are converted to Numpy tile by tile, in `select()`.
    """
    data = layer.data
    meta = layer.meta

    if not _is_array_like(data):
        raise TypeError(f"{label} data ({type(data)}) is not an array")

    if not all(data.shape):
        raise ValueError(f"{label} array has an invalid shape: {data.shape}")

    if meta:
        if len(data.shape) not in meta["dimensionality"]:
            raise ValueError(f"{label} array has the wrong dimensionality.")
