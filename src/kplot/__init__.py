from importlib.metadata import version

from ._colors import get_srgb1, scale_abs, scale_abs_inv
from ._main import plot

__version__ = version("kplot")

__all__ = [
    "get_srgb1",
    "scale_abs",
    "scale_abs_inv",
    "plot",
    #
    "__version__",
]
