from typing import Any

import numpy as np

from imaging_server_kit.remote.serializer import Serializer
from imaging_server_kit.remote.encoding import (
    decode_contents,
    decode_coords,
    encode_contents,
    encode_coords,
)
from imaging_server_kit.types import Layer


class ArrayDataSerializer(Serializer):
    """Data of array layers (Image, Mask), sent as TIFF in their own dtype."""

    @staticmethod
    def serialize(layer: Layer | None) -> str | None:
        if (layer is None) or (layer.data is None):
            return
        return encode_contents(np.asarray(layer.data))

    @staticmethod
    def deserialize(serialized_data: str | None) -> np.ndarray | None:
        if isinstance(serialized_data, str):
            return decode_contents(serialized_data)


class CoordsDataSerializer(Serializer):
    """Data of object layers (Points, Boxes, Vectors, Tracks), sent as float32 coordinates."""

    @staticmethod
    def serialize(layer: Layer | None) -> str | dict | None:
        if (layer is None) or (layer.data is None):
            return
        return encode_coords(layer.data)

    @staticmethod
    def deserialize(serialized_data: Any) -> np.ndarray | None:
        return decode_coords(serialized_data)
