from __future__ import annotations

from typing import Callable, Tuple
from math import pi

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import RendererBase
from matplotlib.font_manager import FontProperties
from matplotlib.image import AxesImage
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter, Locator
from mpl_toolkits.axes_grid1 import axes_size, make_axes_locatable

from ._knum import KNum
from ._colors import get_srgb1, scale_abs_inv, scale_log_abs
from ._quantize import _check, quantize


def _get_k_grid_for_image(
    radius: float, steps: Tuple[int, int]
) -> np.ndarray:
    radsteps, angsteps = steps
    assert radius > 0
    assert radsteps > 0
    assert angsteps > 0

    x = np.linspace(-radius, radius, radsteps)
    y = np.linspace(radius, -radius, radsteps)
    X, Y = np.meshgrid(x, y)

    R = np.hypot(X, Y)
    A = np.arctan2(Y, X) % (2 * np.pi) * (3/2)

    return np.frompyfunc(KNum, 2, 1)(R, A)


def _plot_colors(
    fz,
    extent,
    saturation_adjustment: float = 1.28,
):
    rgb_vals = get_srgb1(
        fz,
        saturation_adjustment=saturation_adjustment,
    )

    print(rgb_vals)

    # set nan values to white
    assert rgb_vals.shape[-1] == 3
    is_nan = np.any(np.isnan(rgb_vals), axis=-1)
    rgb_vals[is_nan] = [1.0, 1.0, 1.0]

    plt.imshow(
        rgb_vals,
        extent=(-extent, extent, -extent, extent),
        # Don't use "nearest" interpolation, it creates color blocking artifacts:
        # <https://github.com/matplotlib/matplotlib/issues/21499>
        # interpolation="nearest",
        origin="lower",
        aspect="equal",
    )


# number of color samples along the colorbars; quantized like an image column with
# this many pixels
_COLORBAR_SAMPLES = 512


def _add_colorbar_arg(cax, saturation_adjustment: float, num_arg_steps: int = 0):
    # arg colorbar
    # create new colormap
    z = np.frompyfunc(KNum, 2, 1)(np.ones(_COLORBAR_SAMPLES), np.linspace(0, 3*np.pi, _COLORBAR_SAMPLES))
    z = quantize(z[:, None], num_arg_steps=num_arg_steps)[:, 0]
    rgb_vals = get_srgb1(
        z,
        abs_scaling=lambda z: np.full_like(z, 0.5),
        saturation_adjustment=saturation_adjustment,
    )
    rgba_vals = np.pad(rgb_vals, ((0, 0), (0, 1)), constant_values=1.0)
    newcmp = colors.ListedColormap(rgba_vals)
    #
    norm = colors.Normalize(vmin=0, vmax=3*np.pi)

    cb1 = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=newcmp), cax=cax)

    cb1.set_label("arg", rotation=0, ha="center", va="top")
    cb1.ax.yaxis.set_label_coords(0.5, -0.03)
    cb1.set_ticks([0, np.pi, 2*np.pi, 3*np.pi])
    cb1.set_ticklabels(
        ["$0$", r"$\pi$", r"$2\pi$", r"$3\pi$"]
    )


def _add_colorbar_abs(cax, abs_step_factor: float = 0):
    # abs colorbar; use the actual (grey) lightness values of the plot
    s = np.linspace(0.0, 1.0, _COLORBAR_SAMPLES)
    r = scale_abs_inv(s)
    r = np.real(quantize(r[:, None].astype(complex), abs_step_factor=abs_step_factor))
    greys = get_srgb1(r[:, 0], saturation_adjustment=0.0)
    greys = np.pad(greys, ((0, 0), (0, 1)), constant_values=1.0)
    norm = colors.Normalize(vmin=0, vmax=1)
    cb0 = plt.colorbar(
        cm.ScalarMappable(norm=norm, cmap=colors.ListedColormap(greys)),
        cax=cax,
    )
    cb0.set_label("abs", rotation=0, ha="center", va="top")
    cb0.ax.yaxis.set_label_coords(0.5, -0.03)

    # Only label what a reader can actually make out in a colored plot: 0, 1, and
    # infinity, i.e., darker or lighter than the mid-tone. With quantization, the ticks
    # around 1 additionally show the step factor.
    if abs_step_factor:
        ks = [-1, 0, 1]
        cb0.set_ticks(
            [0.0, *scale_log_abs(np.array(ks) * np.log(abs_step_factor)), 1.0]
        )
        labels = [_power_label(abs_step_factor, k) for k in ks]
    else:
        cb0.set_ticks([0.0, 0.5, 1.0])
        labels = ["$1$"]
    cb0.set_ticklabels(["$0$", *labels, "$\\infty$"])


def _tick_label_overhang(cax) -> float:
    """How far (in inches) the y tick marks and labels of cax stick out of it."""
    renderer = cax.figure.canvas.get_renderer()
    widths = [
        (t.get_tick_padding() + t.get_pad()) / 72
        + label.get_window_extent(renderer).width / cax.figure.dpi
        for t in cax.yaxis.get_major_ticks()
        for label in (t.label1, t.label2)
        if label.get_visible() and label.get_text()
    ]
    return max(widths, default=0.0)


_FixedRange = tuple[float, float, int]
_Range = tuple[float, float] | _FixedRange


class Plotter:
    """Plot several (precomputed) functions on the same grid, e.g., for animations.

    The grid points are available as Plotter.Z.
    """

    def __init__(self, x_range: _Range, y_range: _Range):
        self.Z = _get_k_grid_for_image(x_range, y_range)
        self.extent = (x_range[0], x_range[1], y_range[0], y_range[1])

    def plot(
        self,
        fz: np.ndarray,
        *,
        num_arg_steps: int = 0,
        abs_step_factor: float = 0,
        add_colorbars: bool = True,
        colorbar_pad: float = 0.2,
        add_axes_labels: bool = True,
        saturation_adjustment: float = 1.28,
    ):
        """Plot the function values fz at the points self.Z.

        fz: Function values, same shape as self.Z (or broadcastable to it).
        num_arg_steps: Quantize the argument: number of hues per full turn, with edges at
            arg = k * 2 * pi / num_arg_steps. 8 is a good choice. 0 (default): no
            quantization.
        abs_step_factor: Quantize the absolute value: a new lightness step each time |f|
            grows by this factor, i.e., edges at |f| = abs_step_factor**k. 0 (default):
            no quantization.
        add_colorbars: Add the colorbar (arg up, abs across).
        colorbar_pad: Gap (in inches) between the plot and the colorbar.
        add_axes_labels: Label the axes Re and Im.
        saturation_adjustment: Chroma of the colors; 0 gives a grey image.
        """
        return _plot(
            self.Z,
            np.broadcast_to(np.asarray(fz), self.Z.shape),
            self.extent,
            num_arg_steps=num_arg_steps,
            abs_step_factor=abs_step_factor,
            add_colorbars=add_colorbars,
            colorbar_pad=colorbar_pad,
            add_axes_labels=add_axes_labels,
            saturation_adjustment=saturation_adjustment,
        )


def _evaluate(f: Callable[[np.ndarray], np.ndarray], Z: np.ndarray) -> np.ndarray:
    # always pass a flat vector, makes it easier for f(); broadcast so that functions
    # returning a scalar (constants) work, too
    fz = np.asarray(f(Z.ravel()))
    return np.broadcast_to(fz, (Z.size,)).reshape(Z.shape)


class _FunctionImage(AxesImage):
    """Image of a function, rendered at draw time on exactly the output pixel grid.

    matplotlib would otherwise resample a precomputed image to the size it gets on
    the canvas, which blurs it and, since it interpolates gamma-encoded sRGB values,
    also shifts the luminance of fine features. Here, the visible part of the
    function's extent is snapped to whole device pixels and rendered at exactly that
    resolution, so the resampling is the identity. This adapts to the figure size,
    savefig(dpi=...), and zooming.
    """

    def __init__(self, ax, render: Callable, extent, **kwargs):
        super().__init__(ax, origin="lower", interpolation="nearest", **kwargs)
        self._render = render
        self._render_key = None
        # placeholder until the first draw (draw() skips images without data)
        self.set_data(np.zeros((1, 1, 4)))
        self.set_extent(extent)

    def make_image(self, renderer, magnification=1.0, unsampled=False):
        if getattr(renderer.draw_image, "__wrapped__", None) is RendererBase.draw_image:
            # layout-only draw (e.g., for savefig(bbox_inches="tight")): matplotlib's
            # RendererBase._draw_disabled() has replaced the draw methods by no-op
            # wrappers; don't evaluate f for nothing
            return None, 0, 0, None
        x0, x1, y0, y1 = self.get_extent()
        # visible part
        (vx0, vx1), (vy0, vy1) = (
            sorted(self.axes.get_xlim()),
            sorted(self.axes.get_ylim()),
        )
        x0, x1, y0, y1 = max(x0, vx0), min(x1, vx1), max(y0, vy0), min(y1, vy1)
        if x0 >= x1 or y0 >= y1:
            return None, 0, 0, None
        # snap to whole device pixels
        trans = self.get_transform()
        corners = trans.transform([(x0, y0), (x1, y1)]) * magnification
        # inverted axes: render in increasing data coordinates, flip the result
        flip_x, flip_y = corners[0] > corners[1]
        (px0, py0), (px1, py1) = np.sort(corners, axis=0)
        px0, py0 = np.floor(px0 + 1e-6), np.floor(py0 + 1e-6)
        px1, py1 = np.ceil(px1 - 1e-6), np.ceil(py1 - 1e-6)
        nx, ny = int(px1 - px0), int(py1 - py0)
        if nx < 1 or ny < 1:
            return None, 0, 0, None
        (x0, y0), (x1, y1) = np.sort(
            trans.inverted().transform(
                np.array([(px0, py0), (px1, py1)]) / magnification
            ),
            axis=0,
        )
        key = (x0, x1, y0, y1, nx, ny)
        if key != self._render_key:
            self.set_data(self._render((x0, x1, nx), (y0, y1, ny)))
            self._render_key = key
        out = self.to_rgba(self._A, bytes=True, norm=False)
        alpha = self._get_scalar_alpha()
        if alpha != 1.0:
            out = out.copy()  # to_rgba may return its input for uint8 data
            out[..., 3] = (out[..., 3] * alpha).astype(np.uint8)
        if flip_x:
            out = out[:, ::-1]
        if flip_y:
            out = out[::-1]
        # The renderer needs a contiguous array.
        out = np.ascontiguousarray(out)
        # The data is on the device pixel grid already. The renderer clips it to the
        # Axes (see plot()). The unsampled path (for vector backends) is only taken
        # with interpolation="none", never here.
        return out, px0 / magnification, py0 / magnification, None


def _check_supersampling(supersampling: int) -> None:
    if supersampling != int(supersampling) or supersampling < 1:
        raise ValueError(
            f"supersampling must be a positive integer, got {supersampling}."
        )


def _check_extent(x_range, y_range) -> tuple[float, float, float, float]:
    extent = (x_range[0], x_range[1], y_range[0], y_range[1])
    if not (extent[0] < extent[1] and extent[2] < extent[3]):
        raise ValueError(f"Expected min < max, got {x_range} and {y_range}.")
    return extent


def _image(
    f, xspec, yspec, num_arg_steps, abs_step_factor, saturation_adjustment, k
) -> np.ndarray:
    """RGBA image of f on the pixel grid, bottom row (Im = ymin) first."""
    Z = _get_z_grid_for_image(xspec, yspec)
    return _render(
        Z,
        _evaluate(f, Z),
        (xspec[1] - xspec[0]) / xspec[2],
        (yspec[1] - yspec[0]) / yspec[2],
        num_arg_steps,
        abs_step_factor,
        saturation_adjustment,
        f=f,
        supersampling=k,
    )


def plot(
    f: Callable[[np.ndarray], np.ndarray],
    radius: float,
    steps: Tuple[int, int],
    *,
    num_arg_steps: int = 0,
    abs_step_factor: float = 0,
    add_colorbars: bool | tuple[bool, bool] = True,
    colorbar_pad: tuple[float, float] = (0.2, 0.5),
    add_axes_rays: bool = True,
    saturation_adjustment: float = 1.28,
    supersampling: int = 4,
):
    """Domain coloring plot of f: hue shows arg f, lightness shows |f|.

    f: Function to plot; gets a 1D array of complex values.
    radius: Radius to evaluate around.
    steps (int, int): Number of steps radially and angularly.
    num_arg_steps: Quantize the argument: number of hues per full turn, with edges at
        arg = k * 2 * pi / num_arg_steps. 8 is a good choice. 0 (default): no
        quantization.
    abs_step_factor: Quantize the absolute value: a new lightness step each time |f|
        grows by this factor, i.e., edges at |f| = abs_step_factor**k. 0 (default):
        no quantization.
    add_colorbars: Add the abs and arg colorbars; a bool or a pair (abs, arg).
    colorbar_pad: Padding of the abs and arg colorbars.
    add_axes_rays: Add rays for e, p, and q.
    saturation_adjustment: Chroma of the colors; 0 gives a grey image.
    """
    Z = _get_k_grid_for_image(radius, steps)
    return _plot(
        Z,
        _evaluate(f, Z),
        radius,
        num_arg_steps=num_arg_steps,
        abs_step_factor=abs_step_factor,
        add_colorbars=add_colorbars,
        colorbar_pad=colorbar_pad,
        add_axes_rays=add_axes_rays,
        saturation_adjustment=saturation_adjustment,
    )


def _render(
    Z: np.ndarray,
    fz: np.ndarray,
    hx: float,
    hy: float,
    num_arg_steps: int,
    abs_step_factor: float,
    saturation_adjustment: float,
    f: Callable[[np.ndarray], np.ndarray] | None = None,
    supersampling: int = 1,
) -> np.ndarray:
    """RGBA image of the values fz on the pixel grid Z (pixel size hx x hy)."""
    du, dv = _gradients(fz, num_arg_steps, abs_step_factor)
    rgba = _rgba(fz, du, dv, num_arg_steps, abs_step_factor, saturation_adjustment)
    if f is None or supersampling == 1:
        return rgba
    quantized = bool(num_arg_steps or abs_step_factor)
    return _supersample(
        f,
        Z,
        (hx, hy),
        rgba,
        _rgba(fz, None, None, 0, 0, saturation_adjustment) if quantized else rgba,
        du,
        dv,
        supersampling,
        num_arg_steps,
        abs_step_factor,
        saturation_adjustment,
    )


def _imshow(ax, rgba: np.ndarray, extent: tuple[float, float, float, float]) -> None:
    """Show a precomputed (fixed-resolution) image, bottom row first."""
    ax.imshow(
        rgba,
        extent=extent,
        # Don't use "nearest" interpolation, it creates color blocking artifacts:
        # <https://github.com/matplotlib/matplotlib/issues/21499>
        origin="lower",
        aspect="equal",
    )


def _plot(
    Z: np.ndarray,
    fz: np.ndarray,
    extent: float,
    *,
    num_arg_steps: int = 0,
    abs_step_factor: float = 0,
    add_colorbars: bool | tuple[bool, bool] = True,
    colorbar_pad: tuple[float, float] = (0.2, 0.5),
    add_axes_rays: bool = True,
    saturation_adjustment: float = 1.28,
):
    """Plot precomputed values fz on the grid Z (fixed resolution)."""
    assert Z.shape == fz.shape
    _check(num_arg_steps, abs_step_factor)
    ny, nx = Z.shape
    ax = plt.gca()
    _imshow(
        ax,
        _render(
            Z,
            fz,
            (extent[1] - extent[0]) / nx,
            (extent[3] - extent[2]) / ny,
            num_arg_steps,
            abs_step_factor,
            saturation_adjustment,
        ),
        extent,
    )
    return _decorate(
        ax,
        num_arg_steps=num_arg_steps,
        abs_step_factor=abs_step_factor,
        add_colorbars=add_colorbars,
        colorbar_pad=colorbar_pad,
        add_axes_labels=add_axes_labels,
        saturation_adjustment=saturation_adjustment,
    )

    if isinstance(add_colorbars, bool):
        add_colorbars = (add_colorbars, add_colorbars)

    ax = plt.gca()
    divider = make_axes_locatable(ax)

    if add_colorbars[0]:
        cax = divider.append_axes("right", size="5%", pad=colorbar_pad[0])
        _add_colorbar_abs(cax, abs_step_factor)

    if add_colorbars[1]:
        # if it's the only colorbar, it gets the first pad
        pad = colorbar_pad[1] if add_colorbars[0] else colorbar_pad[0]
        cax = divider.append_axes("right", size="5%", pad=pad)
        _add_colorbar_arg(cax, saturation_adjustment, num_arg_steps)

    if add_axes_rays:
        for theta in (0, 2 * np.pi / 3, 4 * np.pi / 3):
            line_len = (extent / np.cos(np.pi / 6)) if theta != 0 else extent
            ax.plot(
                [0, line_len * np.cos(theta)],
                [0, line_len * np.sin(theta)],
                color="grey",
                alpha=0.45,  
                linewidth=1,
                zorder=10,   
            )
    
    return plt
