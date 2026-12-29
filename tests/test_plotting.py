"""Tests for the figure sizing and labeling helpers in cluster_pipeline.plotting.common.

These draw small synthetic figures, with no external data or network access.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from astropy.wcs import WCS  # noqa: E402

from cluster_pipeline.constants import COLUMN_WIDTH_IN, TEXT_WIDTH_IN  # noqa: E402
from cluster_pipeline.plotting.common import (  # noqa: E402
    COLORBAR_MARGINS,
    IMAGE_MARGINS,
    _label_offsets,
    add_scalebar,
    add_side_colorbar,
    align_colorbar_labels,
    finalize_figure,
    panel_grid,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("width_in", [COLUMN_WIDTH_IN, TEXT_WIDTH_IN])
def test_page_keeps_the_width_drawn(tmp_path: Path, width_in: float) -> None:
    """A saved page is exactly as wide as the figure, so text prints at its set size."""
    fig, ax = plt.subplots(figsize=(width_in, 2.5))
    ax.set_xlabel("Redshift")
    finalize_figure(fig, save_plots=True, save_path=str(tmp_path), filename="page.pdf")

    page = (tmp_path / "page.pdf").read_bytes()
    width_pt = float(re.search(rb"/MediaBox \[ 0 0 ([\d.]+)", page).group(1))
    assert width_pt == pytest.approx(width_in * 72, abs=0.1)


@pytest.mark.parametrize("rows, columns", [(1, 1), (2, 1), (1, 3), (2, 2)])
def test_panel_grid_gives_square_panels(rows: int, columns: int) -> None:
    """Panels come out square, with the margins that were asked for."""
    figsize, margins = panel_grid(TEXT_WIDTH_IN, rows=rows, columns=columns, **IMAGE_MARGINS)
    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(rows, columns, **margins)
    box = fig.add_subplot(grid[0, 0]).get_position()
    plt.close(fig)

    assert box.width * figsize[0] == pytest.approx(box.height * figsize[1])
    assert box.x0 * figsize[0] == pytest.approx(IMAGE_MARGINS["left"])


def test_cut_off_text_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Saving a figure with text past its edge prints a warning that names the edge."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.5))
    ax.text(1.0, 0.5, "a long label that leaves the page", transform=ax.transAxes)
    finalize_figure(fig, save_plots=True, save_path=str(tmp_path), filename="cut.pdf")
    assert "cut.pdf: cut off at the right" in capsys.readouterr().out


def test_scale_bar_is_as_long_as_its_label() -> None:
    """The bar covers exactly one arcminute, with nothing added by the ends of the line."""
    n_pixels, fov_arcmin = 600, 6.0
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [n_pixels / 2, n_pixels / 2]
    wcs.wcs.cdelt = [-fov_arcmin / 60 / n_pixels, fov_arcmin / 60 / n_pixels]
    wcs.wcs.crval = [154.4, 59.6]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    figsize, margins = panel_grid(COLUMN_WIDTH_IN, rows=1, columns=1, **IMAGE_MARGINS)
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": wcs}, gridspec_kw=margins)
    ax.set_xlim(0, n_pixels)
    ax.set_ylim(0, n_pixels)
    add_scalebar(ax, wcs, 0.29)

    bar = ax.lines[-1]
    start, end = bar.get_xdata()
    plt.close(fig)
    assert end - start == pytest.approx(n_pixels / fov_arcmin)
    assert bar.get_solid_capstyle() == "butt"
    assert [text.get_text() for text in ax.texts] == ["260 kpc", "1\u2032"]


def test_color_bar_labels_line_up() -> None:
    """Stacked color bars get their labels in one column, clear of the longest tick label."""
    figsize, margins = panel_grid(COLUMN_WIDTH_IN, rows=2, columns=1, **COLORBAR_MARGINS)
    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(2, 1, **margins)
    cbars = []
    for row, scale in enumerate((1, 2500)):
        ax = fig.add_subplot(grid[row])
        image = ax.imshow(np.arange(9).reshape(3, 3) * scale)
        cbars.append(add_side_colorbar(fig, image, ax, "Name [unit]"))
    align_colorbar_labels(fig, cbars)

    label_edges = [cbar.ax.yaxis.label.get_window_extent().x0 for cbar in cbars]
    tick_edges = [tick.get_window_extent().x1 for cbar in cbars for tick in cbar.ax.get_yticklabels()]
    plt.close(fig)
    assert label_edges[0] == pytest.approx(label_edges[1], abs=0.5)
    assert min(label_edges) > max(tick_edges)


def test_labels_of_close_markers_stay_apart() -> None:
    """Three markers that overlap still get labels that can be read separately."""
    points = np.array([(100.0, 100.0), (102.0, 103.0), (99.0, 103.0)])
    labels = points + np.array(_label_offsets(points))
    distances = [np.linalg.norm(labels[i] - labels[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    assert min(distances) > 7.0
