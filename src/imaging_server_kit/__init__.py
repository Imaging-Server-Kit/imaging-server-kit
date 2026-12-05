from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    import napari

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"

from .core import (
    algorithm,
    Algorithm,
    MultiAlgorithm,
    combine,
    Stack,
    generate_tiles,
    TileMeta,
    Domain,
    save,
    load,
)
from .core.runner import AlgorithmRunner

from .types import (
    Layer,
    Image,
    Mask,
    Paths,
    Boxes,
    Points,
    Vectors,
    Tracks,
    Float,
    Integer,
    Bool,
    String,
    Choice,
    Notification,
    Null,
    Progress,
    Any,
)

from .merge import merge_layers, LayerMerger

from .demo import multi_algo_tools as tools
from .demo import multi_algo_demos as demos

from .remote import Client, serve
from .gui import to_napari, to_qwidget, to_qupath


def convert(stack: Stack, to: str = "stack") -> Union[Stack, "napari.Viewer"]:
    """Convert a stack into another representation.

    Parameters
    ----------
    stack : Stack
        The stack to convert.
    to : {"stack", "napari"}, default="stack"
        The target representation.

    Returns
    -------
    Stack or napari.Viewer
        With `to="stack"`, a new stack with the same layers. With `to="napari"`, a new
        Napari viewer displaying the layers (requires the `napari` extra).

    Raises
    ------
    ValueError
        If `to` is not supported.

    See Also
    --------
    save : Save a stack to a folder (TIF and CSV files).
    load : Load a stack from a folder.
    """
    supported = ["stack", "napari"]
    if not to in supported:
        raise ValueError(f"{to} is not supported. Please use {supported}")

    if to == "stack":
        return Stack(layers=stack.layers)
    elif to == "napari":
        from imaging_server_kit.core._optional import require_napari

        require_napari()

        from imaging_server_kit.gui.napari_serverkit.napari_stack import NapariStack

        # For napari, we return the viewer directly
        napari_stack = NapariStack(layers=stack.layers)
        return napari_stack.viewer


def run(
    runner: AlgorithmRunner,
    *args,
    algorithm: str | None = None,
    tiled: bool = False,
    tile_size: int = 64,
    tile_overlap: float = 0.0,
    tile_delay: float = 0.0,
    tile_randomize: bool = False,
    stack: Union[Stack, "napari.Viewer"] = None,  # type: ignore
    domain: Domain | None = None,
    **algo_params,
) -> Union[Stack, "napari.Viewer"]:
    """Run an algorithm. Equivalent to `runner.run(...)`.

    See [`AlgorithmRunner.run`][imaging_server_kit.AlgorithmRunner.run] for the
    description of the parameters.

    Parameters
    ----------
    runner : AlgorithmRunner
        An algorithm, an algorithm collection, or a client.

    Returns
    -------
    Stack or napari.Viewer
        The results, as returned by `runner.run(...)`.
    """
    return runner.run(
        *args,
        algorithm=algorithm,
        tiled=tiled,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        tile_delay=tile_delay,
        tile_randomize=tile_randomize,
        stack=stack,
        domain=domain,
        **algo_params,
    )


def info(runner: AlgorithmRunner, algorithm: str | None = None):
    """Open the documentation page of an algorithm. Equivalent to `runner.info(...)`.

    Parameters
    ----------
    runner : AlgorithmRunner
        An algorithm, an algorithm collection, or a client.
    algorithm : str, optional
        Name of the algorithm (only needed with collections and clients).
    """
    return runner.info(algorithm=algorithm)
