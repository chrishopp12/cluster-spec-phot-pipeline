#!/usr/bin/env python3
"""
common.py

Shared Plotting Utilities
---------------------------------------------------------

Provides the foundational helpers that all other plotting modules depend on:
style configuration, figure persistence, simple-WCS and KDE-grid construction,
angular/physical scale bars, and BCG marker overlays.  These are intentionally
kept independent of any specific plot type so they can be composed freely.

Key functions:
  - setup_plot_style()       Set publication rcParams (call from CLI entry
                              points, not at import time)
  - panel_grid()             Size a figure around a grid of panels, from
                              margins in inches
  - axes_in_inches()         Add axes at a position given in inches
  - add_side_colorbar()      Draw a color bar beside a panel, at its height
  - align_colorbar_labels()  Line up the labels of stacked color bars
  - label_stack()            Label a stack of panels in line with the sky
                              panel below it
  - round_ticks()            Tick locator for round numbers
  - finalize_figure()        Save figure to PDF via atomic temp-file staging,
                              optionally display, then close
  - resolve_save_path()      Turn (save_path, filename) into a full path
  - make_simple_wcs()        Build a simple TAN WCS spanning an RA/Dec box
  - evaluate_kde_grid()      Gaussian-KDE a weighted 2D point set onto a mesh
  - add_scalebar()           Draw a scale bar labeled in arcmin and kpc on a
                              WCS axis using the cluster redshift
  - add_legend()             Draw a legend styled for an image or a white
                              background
  - overlay_bcg_markers()    Plot BCG positions as star/circle markers, each
                              with its label beside it

Requirements:
  - astropy, matplotlib, numpy, pandas, scipy

Notes:
  - Every figure is drawn at its printed width (COLUMN_WIDTH_IN or
    TEXT_WIDTH_IN), so text and line sizes are the sizes on the page.
  - finalize_figure() writes to a local temp directory first, then moves
    the file into place, avoiding partial-write issues on network mounts.
  - BCG marker colors follow the _BCG_COLORS palette; the first BCG swaps
    between black/white depending on the background argument.
  - overlay_bcg_markers() accepts either a list of BCG objects or a CSV
    path string for backward compatibility.
"""

from __future__ import annotations

import os
import tempfile
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

from cluster_pipeline.utils import pop_prefixed_kwargs
from cluster_pipeline.utils.coordinates import make_skycoord
from cluster_pipeline.utils.cosmology import redshift_to_proper_distance
from cluster_pipeline.constants import (
    DEFAULT_DPI,
    DEFAULT_MARKER_SIZE_BCG,
    DEFAULT_SCREEN_DPI,
    LABEL_SIZE_PT,
    SMALL_SIZE_PT,
    TICK_SIZE_PT,
)

if TYPE_CHECKING:
    from matplotlib.cm import ScalarMappable
    from matplotlib.colorbar import Colorbar
    from matplotlib.legend import Legend
    from matplotlib.ticker import Locator

    from cluster_pipeline.models.bcg import BCG


SCALEBAR_LENGTHS_ARCMIN = (1, 2, 5, 10, 20)        # Lengths a scale bar can take
SCALEBAR_MIN_IN = 0.2                              # Shortest scale bar on the page, in inches
IMAGE_LEGEND_COLOR = "#1c1c1c"                     # Legend background on a sky image

# Where a label can sit around its marker, in points, in order of preference
LABEL_SPOTS = np.array([
    (7.0, 6.0), (7.0, -6.0), (-7.0, 6.0), (-7.0, -6.0),
    (0.0, 9.0), (0.0, -9.0), (9.0, 0.0), (-9.0, 0.0),
])
LABEL_CLEARANCE = 9.0   # Distance to other markers and labels that is far enough, in points

# Margins around sky panels that fit R.A. and Decl. labels, in inches
IMAGE_MARGINS = {"left": 0.76, "right": 0.12, "bottom": 0.48, "top": 0.06}

# The same margins with room for a color bar and its label at the right
COLORBAR_MARGINS = {**IMAGE_MARGINS, "right": 0.82}


def setup_plot_style() -> None:
    """Set matplotlib rcParams for figures drawn at their printed size.

    Call from CLI entry points, not at import time.
    """
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": SMALL_SIZE_PT,
        "figure.labelsize": LABEL_SIZE_PT,
        "axes.labelsize": LABEL_SIZE_PT,
        "axes.titlesize": LABEL_SIZE_PT,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "patch.linewidth": 0.6,
        "xtick.labelsize": TICK_SIZE_PT,
        "ytick.labelsize": TICK_SIZE_PT,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": SMALL_SIZE_PT,
        "legend.fancybox": False,
        "legend.edgecolor": "0.5",
        "legend.framealpha": 1.0,
        "figure.dpi": DEFAULT_SCREEN_DPI,
        "savefig.dpi": DEFAULT_DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_grid(
    width_in: float,
    *,
    rows: int,
    columns: int,
    left: float,
    right: float,
    bottom: float,
    top: float,
    gap: float = 0.13,
) -> tuple[tuple[float, float], dict[str, float]]:
    """Size a figure so that a grid of square panels fills its width exactly.

    Parameters
    ----------
    width_in : float
        Figure width, in inches.
    rows, columns : int
        Shape of the grid.
    left, right, bottom, top : float
        Margins around the grid, in inches.
    gap : float
        Space between neighboring panels, in inches. [default: 0.13]

    Returns
    -------
    figsize : tuple[float, float]
        Figure width and height, in inches.
    margins : dict[str, float]
        Keyword arguments for ``fig.add_gridspec``.
    """
    panel = (width_in - left - right - (columns - 1) * gap) / columns
    height_in = bottom + top + rows * panel + (rows - 1) * gap
    margins = {
        "left": left / width_in,
        "right": 1 - right / width_in,
        "bottom": bottom / height_in,
        "top": 1 - top / height_in,
        "wspace": gap / panel,
        "hspace": gap / panel,
    }
    return (width_in, height_in), margins


def resolve_save_path(
        save_plots: bool | None = None,
        save_path: str | None = None,
        filename: str | None = None
    ) -> str | None:
    """
    Determine the full save path for a file based on user preferences.

    Parameters
    ----------
    save_plots : bool
        Whether to save plots.
    save_path : str or None
        Directory or full path to save the file.
    filename : str or None
        Filename to use if save_path is a directory.

    Returns
    -------
    str or None
        Full path to save the file, or None if not saving.
    """
    if save_plots and save_path is not None:
        return os.path.join(save_path, filename) if os.path.isdir(save_path) else save_path
    return None


def axes_in_inches(
    fig: plt.Figure,
    left: float,
    bottom: float,
    width: float,
    height: float,
    **kwargs,
) -> plt.Axes:
    """Add axes at a position given in inches from the lower left corner."""
    fig_width, fig_height = fig.get_size_inches()
    box = [left / fig_width, bottom / fig_height, width / fig_width, height / fig_height]
    return fig.add_axes(box, **kwargs)


def add_side_colorbar(
    fig: plt.Figure,
    mappable: ScalarMappable,
    ax: plt.Axes,
    label: str,
    *,
    top_ax: plt.Axes | None = None,
    ticks: Locator | None = None,
    tick_format: str | None = None,
) -> Colorbar:
    """Draw a color bar to the right of a panel, at the height of the panel.

    Parameters
    ----------
    fig : plt.Figure
        The figure, with room at the right of the panel (see COLORBAR_MARGINS).
    mappable : ScalarMappable
        The artist whose colors the bar explains.
    ax : plt.Axes
        The panel.
    label : str
        Label of the color bar.
    top_ax : plt.Axes or None
        A second panel, on top of the first, that the bar also covers. [default: None]
    ticks : Locator or None
        Where the ticks go. None leaves it to matplotlib. [default: None]
    tick_format : str or None
        Format of the tick labels, such as ``"%.3f"``. [default: None]

    Returns
    -------
    cbar : Colorbar
        The color bar.
    """
    fig_width, fig_height = fig.get_size_inches()
    box = ax.get_position()
    top = box.y1 if top_ax is None else top_ax.get_position().y1
    cbar_ax = axes_in_inches(
        fig, box.x1 * fig_width + 0.06, box.y0 * fig_height, 0.09, (top - box.y0) * fig_height,
    )
    cbar = fig.colorbar(mappable, cax=cbar_ax, ticks=ticks, format=tick_format)
    cbar.set_label(label)
    return cbar


def align_colorbar_labels(fig: plt.Figure, cbars: list[Colorbar], *, pad_pt: float = 6.0) -> None:
    """Line up the labels of color bars that are stacked above each other.

    Parameters
    ----------
    fig : plt.Figure
        The figure.
    cbars : list[Colorbar]
        Vertical color bars with the same left edge and width.
    pad_pt : float
        Space between the widest tick label and the labels, in points. [default: 6]
    """
    fig.canvas.draw()   # tick labels have no size until they are drawn
    tick_labels = [tick for cbar in cbars for tick in cbar.ax.get_yticklabels() if tick.get_text()]
    right_edge = max(tick.get_window_extent().x1 for tick in tick_labels) + pad_pt * fig.dpi / 72
    for cbar in cbars:
        x_label, _ = cbar.ax.transAxes.inverted().transform((right_edge, 0))
        cbar.ax.yaxis.set_label_coords(x_label, 0.5)


def label_stack(fig: plt.Figure, panels: list[plt.Axes], sky_ax: plt.Axes, label: str) -> None:
    """Give a stack of panels one y-axis label, in line with the Decl. label below it.

    Parameters
    ----------
    fig : plt.Figure
        The figure.
    panels : list[plt.Axes]
        The panels the label is for, from top to bottom.
    sky_ax : plt.Axes
        The sky panel underneath.
    label : str
        The label.
    """
    fig.canvas.draw()   # the Decl. label has no position until it is drawn
    left = sky_ax.get_tightbbox(fig.canvas.get_renderer()).x0 / fig.bbox.width
    center = (panels[0].get_position().y1 + panels[-1].get_position().y0) / 2
    fig.text(left, center, label, rotation="vertical", ha="left", va="center", fontsize=LABEL_SIZE_PT)


def round_ticks(count: int = 6) -> MaxNLocator:
    """Tick locator for at most ``count`` steps between round numbers."""
    return MaxNLocator(nbins=count, steps=(1, 2, 5, 10))


def finalize_figure(
    fig: plt.Figure,
    show_plots: bool = False,
    save_plots: bool = False,
    save_path: str | None | os.PathLike = None,
    filename: str | None = None,
) -> None:
    """Save a figure at the size it was drawn, optionally show it, then close it.

    Parameters
    ----------
    fig : plt.Figure
        The figure.
    show_plots : bool
        Display the figure. [default: False]
    save_plots : bool
        Save the figure as PDF. [default: False]
    save_path : str or os.PathLike or None
        Directory or full path to save to. [default: None]
    filename : str or None
        Filename to use when save_path is a directory. [default: None]

    Notes
    -----
    The page is never cropped, because cropping changes the width and with it
    the printed size of the text. A warning names any figure whose contents
    run past an edge.
    """
    save_file = resolve_save_path(save_plots, save_path, filename)

    if save_file:
        save_file = Path(save_file)
        save_file.parent.mkdir(parents=True, exist_ok=True)
        _warn_if_cut_off(fig, save_file.name)

        # Stage to a guaranteed-local temp dir, then move into final location.
        with tempfile.TemporaryDirectory() as td:
            staged = Path(td) / save_file.name

            # Avoid Type3 embedding path; keep PDF output consistent
            with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
                fig.savefig(staged, dpi=DEFAULT_DPI)

            shutil.move(str(staged), str(save_file))

    if show_plots:
        try:
            fig.canvas.draw_idle()
        except Exception:
            pass
        plt.show()

    if save_plots or show_plots:
        plt.close(fig)


def _warn_if_cut_off(fig: plt.Figure, name: str) -> None:
    """Print a warning when something in a figure runs past the page."""
    fig.canvas.draw()   # sky labels have no final position until they are drawn
    width, height = fig.get_size_inches()
    drawn = fig.get_tightbbox()
    overrun = {
        "left": -drawn.x0,
        "bottom": -drawn.y0,
        "right": drawn.x1 - width,
        "top": drawn.y1 - height,
    }
    edges = [edge for edge, inches in overrun.items() if inches > 0.01]
    if edges:
        print(f"  [WARNING] {name}: cut off at the {' and '.join(edges)}")


def make_simple_wcs(ra_min, ra_max, dec_min, dec_max, npix):
    """Build a simple TAN (gnomonic) WCS spanning an RA/Dec box on an npix x npix grid.

    Parameters
    ----------
    ra_min, ra_max, dec_min, dec_max : float
        Bounding box of the field, in degrees.
    npix : int
        Number of pixels per side.

    Returns
    -------
    astropy.wcs.WCS
        A 2D WCS centered on the box.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [npix / 2, npix / 2]
    wcs.wcs.cdelt = [-(ra_max - ra_min) / npix, (dec_max - dec_min) / npix]
    wcs.wcs.crval = [(ra_max + ra_min) / 2, (dec_max + dec_min) / 2]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def evaluate_kde_grid(x, y, weights, bandwidth, npix):
    """Gaussian-KDE a 2D point set onto a regular npix x npix mesh.

    The caller supplies ``x``/``y`` already in the desired coordinate space
    (WCS pixels, tangent-plane offsets, ...); this evaluates the KDE over a grid
    spanning the data extent. Callers handle any coordinate transform themselves.

    Parameters
    ----------
    x, y : ndarray
        Point coordinates in a common 2D space.
    weights : ndarray or None
        Per-point KDE weights.
    bandwidth : float or str
        ``bw_method`` passed to ``scipy.stats.gaussian_kde``.
    npix : int
        Grid resolution per side.

    Returns
    -------
    x_mesh, y_mesh, density : ndarray
        Meshgrid coordinates and evaluated density, each shape (npix, npix).
    """
    kde = gaussian_kde(np.vstack([x, y]), bw_method=bandwidth, weights=weights)
    x_grid = np.linspace(x.min(), x.max(), npix)
    y_grid = np.linspace(y.min(), y.max(), npix)
    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)
    density = kde(np.vstack([x_mesh.ravel(), y_mesh.ravel()])).reshape(x_mesh.shape)
    return x_mesh, y_mesh, density


def _halo(color: str) -> list[path_effects.AbstractPathEffect]:
    """A thin edge that keeps text readable over an image."""
    return [path_effects.withStroke(linewidth=1.5, foreground=color)]


def _scalebar_length(arcmin_per_inch: float) -> float:
    """One arcminute, or longer in a field so wide that it would be too short to see."""
    for length in SCALEBAR_LENGTHS_ARCMIN:
        if length >= SCALEBAR_MIN_IN * arcmin_per_inch:
            return length
    return SCALEBAR_LENGTHS_ARCMIN[-1]


def add_scalebar(
    ax: plt.Axes,
    wcs: WCS,
    redshift: float,
    scalebar_arcmin: float | None = None,
    color: str = "white",
    fontsize: float = SMALL_SIZE_PT,
    **kwargs,
) -> None:
    """Draw a scale bar at the lower left, with kpc above it and arcmin below.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to add the scale bar to.
    wcs : astropy.wcs.WCS
        WCS of the image shown on the axis.
    redshift : float
        Redshift for the physical scale.
    scalebar_arcmin : float or None
        Length in arcmin. None picks one from the scale on the page. [default: None]
    color : str
        Color of the bar and its labels. [default: 'white']
    fontsize : float
        Label size, in points. [default: 7]
    **kwargs
        Namespaced overrides, which take precedence over the arguments above:
          - scalebar_arcmin, scalebar_color, scalebar_fontsize
          - scalebar_* : any ax.text() kwarg
          - scalebar_plot_color, scalebar_plot_lw
          - scalebar_plot_* : any ax.plot() kwarg
          - scalebar_kwargs, scalebar_plot_kwargs : dict
    """
    # Namespaced kwarg overrides (scalebar_* takes precedence if supplied)
    text_kwargs = pop_prefixed_kwargs(kwargs, "scalebar")
    plot_kwargs = text_kwargs.pop("plot_kwargs", {}).copy()
    plot_kwargs.update(pop_prefixed_kwargs(text_kwargs, "plot"))
    scalebar_arcmin = text_kwargs.pop("arcmin", scalebar_arcmin)
    color = text_kwargs.pop("color", color)
    fontsize = text_kwargs.pop("fontsize", fontsize)
    plot_color = plot_kwargs.pop("color", color)
    plot_lw = plot_kwargs.pop("lw", 1.5)

    # Bar length on the image and on the sky
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    arcmin_per_pixel = proj_plane_pixel_scales(wcs)[0] * 60
    if scalebar_arcmin is None:
        panel_width_in = ax.get_position().width * ax.figure.get_figwidth()
        scalebar_arcmin = _scalebar_length((x_max - x_min) * arcmin_per_pixel / panel_width_in)
    length_pixels = scalebar_arcmin / arcmin_per_pixel
    length_kpc = redshift_to_proper_distance(redshift) * scalebar_arcmin * u.arcmin.to(u.rad)

    # Bar and label
    x_start = x_min + 0.05 * (x_max - x_min)
    y_start = y_min + 0.075 * (y_max - y_min)
    ax.plot(
        [x_start, x_start + length_pixels],
        [y_start, y_start],
        color=plot_color,
        lw=plot_lw,
        solid_capstyle="butt",
        zorder=100,
        **plot_kwargs,
    )
    label_style = dict(
        textcoords="offset points",
        ha="center",
        color=color,
        fontsize=fontsize,
        path_effects=_halo("white" if color == "black" else "black"),
        zorder=100,
        **text_kwargs,
    )
    middle = (x_start + length_pixels / 2, y_start)
    ax.annotate(f"{round(length_kpc, -1):.0f} kpc", middle, xytext=(0, 2.5), va="bottom", **label_style)
    ax.annotate(f"{scalebar_arcmin:g}\u2032", middle, xytext=(0, -2.5), va="top", **label_style)


def add_legend(
    ax: plt.Axes,
    handles: list,
    labels: list[str],
    *,
    loc: str,
    background: str = "light",
    markerscale: float = 1.0,
    zorder: int = 200,
) -> Legend:
    """Draw a legend that reads on a sky image or on a white background.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to draw on.
    handles, labels : list
        Legend entries.
    loc : str
        Legend location.
    background : str
        ``"dark"`` for a sky image, ``"light"`` for white. [default: "light"]
    markerscale : float
        Size of the markers relative to the plot. [default: 1.0]
    zorder : int
        Z-order for the legend. [default: 200]

    Returns
    -------
    legend : matplotlib.legend.Legend
        The legend.
    """
    on_image = background == "dark"
    legend = ax.legend(
        handles,
        labels,
        loc=loc,
        frameon=True,
        facecolor=IMAGE_LEGEND_COLOR if on_image else "white",
        edgecolor="none" if on_image else "0.5",
        labelcolor="white" if on_image else "black",
        framealpha=0.85 if on_image else 1.0,
        markerscale=markerscale,
    )
    legend.set_zorder(zorder)
    return legend


# --------------------------------------------------------------------------
# Default BCG marker palette (indexed by position in the BCG list)
# --------------------------------------------------------------------------
_BCG_COLORS = [
    'white',        # swapped to black on light backgrounds
    'tab:green',
    'tab:purple',
    'tab:cyan',
    'tab:pink',
    'gold',
    'tab:orange',
    'tab:green',
    'tab:purple',
    'tab:pink',
]


def _bcgs_from_csv(path: str) -> list[BCG]:
    """Read a BCGs.csv file and return a list of BCG objects.

    This keeps backward compatibility for callers that still pass a file path.
    """
    from cluster_pipeline.models.bcg import BCG

    df = pd.read_csv(path)
    bcgs: list[BCG] = []
    for i, row in df.iterrows():
        bcg = BCG.from_dataframe_row(row, bcg_id=i + 1)
        # Assign a default label if the CSV didn't provide one
        if not bcg.label or bcg.label == str(bcg.bcg_id):
            if i < 5:
                bcg.label = str(i + 1)
            else:
                bcg.label = chr(ord("A") + i - 5)  # "A", "B", "C", ...
        bcgs.append(bcg)
    return bcgs


def _label_offsets(points: np.ndarray) -> list[np.ndarray]:
    """Choose a spot beside each marker that is clear of other markers and labels.

    Parameters
    ----------
    points : np.ndarray
        Marker positions on the page, in points, with shape (n, 2).

    Returns
    -------
    offsets : list[np.ndarray]
        Offset from each marker to the center of its label, in points.
    """
    occupied = [np.asarray(point) for point in points]
    offsets = []
    for index, point in enumerate(points):
        spots = point + LABEL_SPOTS
        others = np.array(occupied[:index] + occupied[index + 1:]).reshape(-1, 2)
        if len(others) == 0:
            best = 0
        else:
            distances = np.linalg.norm(spots[:, np.newaxis] - others, axis=2)
            # The first spot with enough room, or else the roomiest one
            best = int(np.argmax(np.minimum(distances.min(axis=1), LABEL_CLEARANCE)))
        offsets.append(LABEL_SPOTS[best])
        occupied.append(spots[best])
    return offsets


def overlay_bcg_markers(
    ax: plt.Axes,
    bcgs: list[BCG] | str,
    background: str = "light",
    zorder: int = 150,
) -> plt.Axes:
    """Mark BCGs on a WCS-aware axis, each with its label beside it.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to plot markers on (should be WCS-aware).
    bcgs : list[BCG] or str
        BCG objects to plot, or path to a BCGs.csv file for backward
        compatibility.
    background : str
        ``"light"`` or ``"dark"`` -- controls the color of BCG 1 and of the
        labels (black on light backgrounds, white on dark). [default: "light"]
    zorder : int
        Z-order for the markers and labels. [default: 150]

    Returns
    -------
    ax : matplotlib.axes.Axes
        The input axis, for optional chaining.
    """
    # Accept either a list of BCG objects or a CSV path (backward compat)
    if isinstance(bcgs, (str, os.PathLike)):
        bcgs = _bcgs_from_csv(str(bcgs))

    if len(bcgs) == 0:
        return ax

    text_color, edge_color = ("black", "white") if background == "light" else ("white", "black")
    sky = ax.get_transform("icrs")
    on_screen = sky.transform([(bcg.ra, bcg.dec) for bcg in bcgs])
    offsets = _label_offsets(on_screen * 72 / ax.figure.dpi)

    for i, bcg in enumerate(bcgs):
        # Explicit BCG color, else the palette; BCG 1 follows the background
        color = getattr(bcg, "color", None) or _BCG_COLORS[i % len(_BCG_COLORS)]
        if i == 0:
            color = text_color

        # Stars for the first 5 (bcg_id 1-5), circles for the rest
        coord = make_skycoord([bcg.ra], [bcg.dec])
        ax.scatter(
            coord.ra.deg,
            coord.dec.deg,
            marker="*" if bcg.bcg_id <= 5 else "o",
            edgecolor=color,
            facecolor="none",
            linewidth=0.8,
            s=DEFAULT_MARKER_SIZE_BCG,
            zorder=zorder,
            transform=sky,
        )
        # A label starts beside its marker and extends away from it
        x_offset, y_offset = offsets[i]
        side = int(np.sign(x_offset))
        ax.annotate(
            str(bcg.label or bcg.bcg_id),
            (coord.ra.deg[0], coord.dec.deg[0]),
            xycoords=sky,
            xytext=(x_offset - 2 * side, y_offset),
            textcoords="offset points",
            ha={-1: "right", 0: "center", 1: "left"}[side],
            va="center",
            color=text_color,
            fontweight="bold",
            path_effects=_halo(edge_color),
            annotation_clip=True,
            zorder=zorder,
        )

    return ax
