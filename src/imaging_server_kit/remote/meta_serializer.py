from typing import Any

from imaging_server_kit.remote.serializer import Serializer
from imaging_server_kit.remote.encoding import decode_value, encode_value
from imaging_server_kit.types.layer import Layer


class MetaSerializer(Serializer):
    @staticmethod
    def serialize(layer: Layer | None) -> dict | None:
        if layer is not None:
            if layer.meta is not None:
                return encode_value(layer.meta)
            else:
                return {}

    @staticmethod
    def deserialize(serialized_meta: dict) -> Any:
        return decode_value(serialized_meta)
