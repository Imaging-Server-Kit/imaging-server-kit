import warnings
from functools import partial, update_wrapper, wraps
from inspect import _empty, getdoc, isgeneratorfunction, signature
from typing import TYPE_CHECKING, Any, Generic, ParamSpec, Union, overload
from collections.abc import Callable, Generator

if TYPE_CHECKING:
    import napari

import numpy as np
import skimage.io
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    create_model,
    field_validator,
)
from imaging_server_kit.core.errors import AlgorithmRuntimeError
import imaging_server_kit.core._etc as etc
import imaging_server_kit.types as skt
from imaging_server_kit.core.stack import Stack
from imaging_server_kit.core.domain import Domain
from imaging_server_kit.core.runner import (
    AlgorithmRunner,
    validate_algorithm,
)
from imaging_server_kit.types import DATA_TYPES, Layer, layer_factory
from imaging_server_kit.validation.layer_validator import LayerValidator

TYPE_MAPPINGS: dict[Any, type[Layer]] = {
    int: skt.Integer,
    float: skt.Float,
    bool: skt.Bool,
    str: skt.String,
    np.ndarray: skt.Image,
    type(None): skt.Null,
    skt.Image: skt.Image,
    skt.Mask: skt.Mask,
    skt.Points: skt.Points,
    skt.Vectors: skt.Vectors,
    skt.Boxes: skt.Boxes,
    skt.Paths: skt.Paths,
    skt.Tracks: skt.Tracks,
    skt.Float: skt.Float,
    skt.Integer: skt.Integer,
    skt.Bool: skt.Bool,
    skt.String: skt.String,
    skt.Notification: skt.Notification,
}


### Parameters parsing ###


class Parameters(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)


def _layer_from_type(hinted_type, default, param_name: str) -> Layer:
    if hinted_type not in TYPE_MAPPINGS:
        warnings.warn(
            f"Parameter `{param_name}` is of an unrecognized type "
            f"(`Hinted: {hinted_type}` ; Default: `{default}`). "
            "It will be treated as a `sk.Any` type and the default value will be ignored.",
            stacklevel=2,
        )
        return skt.Any(name=param_name)

    cls: type[Layer] = TYPE_MAPPINGS[hinted_type]
    return (
        cls(name=param_name)
        if default is _empty
        else cls(name=param_name, default=default)
    )


def _resolve_param_layer(param_name: str, annotation, default) -> Layer:
    """Resolve a parameter to its Layer type from a type hint annotation or a default value."""
    # First we check if a type hint was provided:
    if annotation is not _empty:
        return _layer_from_type(annotation, default, param_name)

    # If not, we check if there are recognizable defaults:
    if default is _empty:
        if param_name in DATA_TYPES:
            return DATA_TYPES[param_name]()
        return skt.Any(name=param_name)

    if isinstance(default, Layer):
        return default

    return _layer_from_type(type(default), default, param_name)


def _parse_run_func_signature(
    func: Callable, parameters: dict[str, Layer]
) -> dict[str, Layer]:
    resolved = dict(parameters)

    for param_name, param in signature(func).parameters.items():
        if param_name in resolved:
            if not isinstance(resolved[param_name], Layer):
                raise TypeError(f"Parameter '{param_name}' should be a Layer instance.")
            continue
        resolved[param_name] = _resolve_param_layer(
            param_name, param.annotation, param.default
        )

    return resolved


def _field_constraints_from_layer(layer: Layer) -> dict:
    meta = layer.meta or {}
    constraints = {}
    if "default" in meta:
        constraints["default"] = meta["default"]
    if "min" in meta:
        constraints["ge"] = meta["min"]
    if "max" in meta:
        constraints["le"] = meta["max"]

    return {
        "title": layer.name,
        "description": meta.get("description"),
        "json_schema_extra": {"param_type": layer.kind} | meta,
        **constraints,
    }


def _parse_pydantic_params_schema(
    run_algorithm_func: Callable, params_from_decorator: dict
):
    parsed_params = _parse_run_func_signature(run_algorithm_func, params_from_decorator)

    fields, validators = {}, {}

    for param_name, layer in parsed_params.items():
        validators[f"validate_{param_name}"] = field_validator(
            param_name, mode="after"
        )(partial(LayerValidator.validate, layer=layer))
        fields[param_name] = (layer.type, Field(**_field_constraints_from_layer(layer)))

    return create_model(
        "Parameters", __base__=Parameters, __validators__=validators, **fields
    )


### Function output parsing ###


def _parse_output(payload: Any) -> Layer:
    if isinstance(payload, Layer):
        return payload
    if isinstance(payload, tuple(TYPE_MAPPINGS.keys())):  # Not a data layer...
        # Look up the closest mapped class, for subclasses like np.float64 (a float)
        cls: type[Layer] = next(
            TYPE_MAPPINGS[c] for c in type(payload).__mro__ if c in TYPE_MAPPINGS
        )
        return cls(data=payload)
    else:
        # Unidentified return types are wrapped as the `Any` type:
        return skt.Any(data=payload)


def _parse_payload(payload: Any) -> list[Layer] | Layer:
    if isinstance(payload, (list, tuple)):  # Multiple returns
        return [_parse_payload(p) for p in payload]  # type: ignore
    else:
        return _parse_output(payload)


def _parse_user_func_output(payload: Any) -> Stack:
    """Parse the user's function output to a Stack object."""
    # payload => List[Layer]
    layers = _parse_payload(payload)
    if not isinstance(layers, list):
        layers = [layers]

    # List[Layer] => Stack
    return Stack(layers=layers)


### Generator utility ###


def _yields_then_return(gen: Generator) -> Generator[Any, None, None]:
    """Yield a generator's values, then its return value (if not None)."""
    value = yield from gen
    if value is not None:
        yield value


### Algorithm implementation ###

# Parameters of the wrapped function, so that IDEs can autocomplete them on the Algorithm
P = ParamSpec("P")


class Algorithm(AlgorithmRunner, Generic[P]):
    """An algorithm built by wrapping a Python function.

    Algorithms are usually created with the `@sk.algorithm` decorator rather than
    instantiated directly. They can still be called like the wrapped function, and
    also implement the shared [`AlgorithmRunner`][imaging_server_kit.AlgorithmRunner]
    interface (`run()`, `get_sample()`, `info()`, etc.).

    Parameters
    ----------
    run_algorithm_func : callable
        The Python function to convert.
    parameters : dict, optional
        Parameter annotations, mapping parameter names to data layers (e.g.
        `{"sigma": sk.Float(min=0, default=1.0)}`). Parameters that are not annotated
        are resolved from type hints, default values, or variable names.
    name : str, optional
        A name for the algorithm. Defaults to the name of the function.
    description : str, optional
        A short description, displayed on the algorithm documentation page. Defaults
        to the docstring of the function.
    tags : list of str, optional
        A list of tags (arbitrary), displayed on the algorithm documentation page.
    project_url : str, optional
        A link to a related project, or to the original project, displayed on the
        algorithm documentation page.
    metadata_file : str, default="metadata.yaml"
        A path to a YAML file with algorithm metadata.
    samples : list of dict, optional
        Samples for the algorithm. Each sample is a dictionary mapping parameter
        names to example values. Sample images can be NumPy arrays, URLs, or paths to
        local files readable by `skimage.io.imread`.
    tileable : bool, default=False
        Whether the algorithm can be run tile-by-tile.
    copy_inputs : bool, default=True
        Whether the function receives copies of the array data passed to it (images,
        masks, points...). Set it to `False` to save ~2X memory (but make sure the function does
        not modify its inputs in place).

    Attributes
    ----------
    name : str
        The name of the algorithm.
    parameters_model : pydantic.BaseModel
        A Pydantic model used to validate the algorithm parameters.
    samples : list of dict
        The samples of the algorithm.
    algo_info : dict
        Metadata about the algorithm.
    algorithms : list of str
        A list containing the name of the algorithm.
    tileable : bool
        Whether the algorithm can be run tile-by-tile.
    copy_inputs : bool
        Whether the function receives copies of the array data passed to it.
    """

    def __init__(
        self,
        run_algorithm_func: Callable[P, Any],
        parameters: dict[str, Any] | None = None,
        name: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        project_url: str = "https://github.com/Imaging-Server-Kit/imaging-server-kit",
        metadata_file: str = "metadata.yaml",
        samples: list[dict[str, Any]] | None = None,
        tileable: bool = False,
        copy_inputs: bool = True,
    ):
        # Initialize mutables
        if tags is None:
            tags = []
        if samples is None:
            samples = []
        if parameters is None:
            parameters = {}

        # Resolve the description (if None => use the function's docstring)
        if description is None:
            description = getdoc(run_algorithm_func) or ""

        # Resolve the algo name (if None => use algo function name)
        if name is None:
            name = run_algorithm_func.__name__
        self._name = name

        # Algorithm's run function from the user
        self._run_algorithm_func: Callable[..., Any] = run_algorithm_func
        update_wrapper(self, self._run_algorithm_func)  # improve function emulation

        # Samples
        self.samples = samples

        # Tileability
        self._tileable = tileable

        # Whether the function receives copies of its inputs
        self._copy_inputs = copy_inputs

        # Resolve the Pydantic parameters model
        self.parameters_model = _parse_pydantic_params_schema(
            run_algorithm_func, parameters
        )

        # Initialize metadata info
        self.algo_info = etc.parse_algo_info(
            metadata_file, self._name, description, project_url, tags
        )

        self._algorithms = [self._name]

    @property
    def name(self) -> str:
        return self._name

    @property
    def algorithms(self) -> list[str] | tuple[str, ...]:
        return self._algorithms

    @algorithms.setter
    def algorithms(self, algorithms: list[str] | tuple[str, ...]):
        self._algorithms = algorithms

    @property
    def tileable(self) -> bool:
        return self._tileable

    @tileable.setter
    def tileable(self, value: bool):
        if not isinstance(value, bool):
            raise TypeError(f"Value must be bool, got {type(value).__name__}")
        self._tileable = value

    @property
    def copy_inputs(self) -> bool:
        return self._copy_inputs

    @copy_inputs.setter
    def copy_inputs(self, value: bool):
        if not isinstance(value, bool):
            raise TypeError(f"Value must be bool, got {type(value).__name__}")
        self._copy_inputs = value

    # Overloads only give IDEs the wrapped function's parameters along with the run options
    # (keep the second overload in sync with `AlgorithmRunner.run`)
    @overload
    def run(
        self, *args: P.args, **kwargs: P.kwargs
    ) -> Union[Stack, "napari.Viewer"]: ...

    @overload
    def run(
        self,
        *args: Any,
        algorithm: str | None = None,
        tiled: bool = False,
        tile_size: int = 64,
        tile_overlap: float = 0.0,
        tile_delay: float = 0.0,
        tile_randomize: bool = False,
        stack: Union[Stack, "napari.Viewer"] = None,  # type: ignore
        domain: Domain | None = None,
        **algo_params: Any,
    ) -> Union[Stack, "napari.Viewer"]: ...

    @wraps(AlgorithmRunner.run)  # keeps the base signature and docstring at runtime
    def run(self, *args, **kwargs):
        return super().run(*args, **kwargs)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Any:
        # Get a Stack object
        stack = self.run(*args, **kwargs)

        # Only return the data to emulate the wrapped function behavior
        to_return = [l.data for l in stack]
        n_returns = len(to_return)
        if n_returns == 0:
            return
        elif n_returns == 1:
            return to_return[0]
        else:
            return to_return

    def __str__(self):
        return f"{self.name} (algorithm)"

    def __getattr__(self, name):
        """
        Algorithm attributes emulate function attributes
        (e.g. __doc__, __name__, __annotations__, __defaults__...)
        """
        return getattr(self._run_algorithm_func, name)

    @validate_algorithm
    def info(self, algorithm: str | None = None) -> None:
        """Create and open the algorithm info page in a web browser."""
        algo_params_schema = self.get_parameters(algorithm)
        etc.open_doc_link(algo_params_schema, algo_info=self.algo_info)

    @validate_algorithm
    def get_parameters(self, algorithm: str | None = None) -> dict[str, Any]:
        return self.parameters_model.model_json_schema()

    @validate_algorithm
    def get_sample(
        self, algorithm: str | None = None, idx: int = 0
    ) -> Stack | None:
        n_samples = self.get_n_samples(algorithm)
        if n_samples == 0:
            return

        if (idx < 0) or (idx > n_samples - 1):
            raise ValueError(
                f"Algorithm provides {n_samples} samples. Max value for `idx` is {n_samples-1}!"
            )

        algo_params_defs = self.get_parameters(algorithm)["properties"]
        signature_params = self.get_signature_params(algorithm)
        resolved_params = etc.resolve_params(
            algo_param_defs=algo_params_defs,
            signature_params=signature_params,
            args=(),
            algo_params=self.samples[idx],
        )
        # Convert the sample to a Stack object
        sample_stack = Stack()
        for param_name, param_value in resolved_params.items():
            kind = algo_params_defs.get(param_name).get("param_type")
            if (kind in ["image", "mask"]) and (not isinstance(param_value, np.ndarray)):
                param_value = skimage.io.imread(param_value)

            # Set Min/Max contrast limits for images, by default
            kw = {}
            if kind == "image":
                kw["contrast_limits"] = [
                    float(param_value.min()),
                    float(param_value.max()),
                ]

            layer = layer_factory(kind=kind, data=param_value, name=param_name, **kw)
            sample_stack.add(layer)

        return sample_stack

    @validate_algorithm
    def get_n_samples(self, algorithm: str | None = None) -> int:
        return len(self.samples)

    @validate_algorithm
    def is_tileable(self, algorithm: str | None = None) -> bool:
        return self.tileable

    @validate_algorithm
    def get_signature_params(self, algorithm: str | None = None) -> list[str]:
        """List parameter names of the algo run function."""
        return list(signature(self._run_algorithm_func).parameters.keys())

    def _stream(
        self, algorithm: str, params_stack: Stack
    ) -> Generator[Stack, None, None]:
        """Generator that runs an algorithm using given parameters."""
        algo_params = {l.name: l.data for l in params_stack.layers}

        # Give the function its own copy of the data, so that in-place changes don't
        # modify the caller's data (NumPy arrays are passed by reference)
        if self.copy_inputs:
            algo_params = {k: _copy_param(v) for k, v in algo_params.items()}

        # Validate parameters `manually` with Pydantic (raises a ValidationError)
        self.parameters_model(**algo_params)

        # If user-defined run function has `yield` statements:
        if isgeneratorfunction(self._run_algorithm_func):
            gen = _yields_then_return(self._run_algorithm_func(**algo_params))
            try:
                for payload in gen:
                    yield _parse_user_func_output(payload)
            except AlgorithmRuntimeError:
                raise
            except Exception as e:
                raise AlgorithmRuntimeError(algorithm=algorithm, error=e)
        # Otherwise:
        else:
            try:
                payload = self._run_algorithm_func(**algo_params)
                yield _parse_user_func_output(payload)
            except Exception as e:
                raise AlgorithmRuntimeError(algorithm=algorithm, error=e)


def _copy_param(data: Any) -> Any:
    """Copy mutable array data (arrays, or lists of arrays); return other values as-is."""
    if isinstance(data, np.ndarray):
        return data.copy()
    if isinstance(data, list):
        return [d.copy() if isinstance(d, np.ndarray) else d for d in data]
    return data


def as_runner(obj: AlgorithmRunner | Callable) -> AlgorithmRunner:
    """Return `obj` if it is already a runner; otherwise, convert the Python function to an algorithm."""
    if isinstance(obj, AlgorithmRunner):
        return obj
    return Algorithm(obj)


@overload
def algorithm(func: Callable[P, Any]) -> Algorithm[P]: ...


@overload
def algorithm(
    func: None = None,
    *,
    parameters: dict[str, Any] | None = None,
    name: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
    project_url: str = "https://github.com/Imaging-Server-Kit/imaging-server-kit",
    metadata_file: str = "metadata.yaml",
    samples: list[dict[str, Any]] | None = None,
    tileable: bool = False,
    copy_inputs: bool = True,
) -> Callable[[Callable[P, Any]], Algorithm[P]]: ...


def algorithm(
    func: Callable | None = None,
    parameters: dict[str, Any] | None = None,
    name: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
    project_url: str = "https://github.com/Imaging-Server-Kit/imaging-server-kit",
    metadata_file: str = "metadata.yaml",
    samples: list[dict[str, Any]] | None = None,
    tileable: bool = False,
    copy_inputs: bool = True,
) -> Algorithm[P] | Callable[[Callable[P, Any]], Algorithm[P]]:
    """Convert a Python function into an algorithm.

    Typically used as a decorator, with or without arguments: `@sk.algorithm` or
    `@sk.algorithm(...)`.

    Parameters
    ----------
    func : callable, optional
        The Python function to convert. Passed implicitly when used as a decorator.
    parameters : dict, optional
        Parameter annotations, mapping parameter names to data layers (e.g.
        `{"sigma": sk.Float(min=0, default=1.0)}`). Parameters that are not annotated
        are resolved from type hints, default values, or variable names.
    name : str, optional
        A name for the algorithm. Defaults to the name of the function.
    description : str, optional
        A short description, displayed on the algorithm documentation page. Defaults
        to the docstring of the function.
    tags : list of str, optional
        A list of tags (arbitrary), displayed on the algorithm documentation page.
    project_url : str, optional
        A link to a related project, or to the original project, displayed on the
        algorithm documentation page.
    metadata_file : str, default="metadata.yaml"
        A path to a YAML file with algorithm metadata.
    samples : list of dict, optional
        Samples for the algorithm. Each sample is a dictionary mapping parameter
        names to example values. Sample images can be NumPy arrays, URLs, or paths to
        local files readable by `skimage.io.imread`.
    tileable : bool, default=False
        Whether the algorithm can be run tile-by-tile.
    copy_inputs : bool, default=True
        Whether the function receives copies of the array data passed to it (images,
        masks, points...). Set it to `False` to save memory, only if the function does
        not modify its inputs in place: otherwise, the caller's data is modified.

    Returns
    -------
    Algorithm
        The algorithm. When called with keyword arguments only, a decorator
        returning the algorithm.

    Examples
    --------
    >>> @sk.algorithm(parameters={"threshold": sk.Integer(min=0, max=255, default=128)})
    ... def threshold_algo(image, threshold):
    ...     return sk.Mask(image > threshold)
    """

    def _decorate(run_algorithm_func: Callable[P, Any]) -> Algorithm[P]:
        return Algorithm(
            run_algorithm_func=run_algorithm_func,
            parameters=parameters,
            name=name,
            description=description,
            tags=tags,
            project_url=project_url,
            metadata_file=metadata_file,
            samples=samples,
            tileable=tileable,
            copy_inputs=copy_inputs,
        )

    if func is not None and callable(func):
        return _decorate(func)

    return _decorate
