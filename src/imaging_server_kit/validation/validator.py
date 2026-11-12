from abc import ABC, abstractmethod
from imaging_server_kit.types import Layer


class Validator(ABC):
    """
    Methods
    -------
    validate():
        Validate a layer's internal attributes.
    """

    @staticmethod
    @abstractmethod
    def validate(layer: Layer | None) -> None: ...


class DefaultValidator(Validator):
    @staticmethod
    def validate(layer: Layer | None) -> None:
        pass
