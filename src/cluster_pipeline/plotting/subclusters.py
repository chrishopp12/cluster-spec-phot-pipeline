#!/usr/bin/env python3
"""
subclusters.py

Subcluster Multi-Panel Publication Figures
---------------------------------------------------------

The pipeline's primary figure factory: composites optical images, X-ray and
luminosity-density contours, redshift-coded member scatters, bisector region
arcs, and per-subcluster redshift/velocity histograms into the single- and
multi-panel publication figures.  Most functions stack the lower-level
plotters from plotting.optical / plotting.xray / plotting.arcs; the GMM and
velocity diagnostics were relocated here from subclusters/statistics.py.

Key functions:
  - plot_subcluster_members_and_regions()      Members + bisector arcs on optical
  - plot_redshift_and_subclusters_figure()     2-panel: redshift overlay + regions
  - plot_stacked_redshift_histograms()         Stacked per-subcluster z histograms
  - plot_redshift_histogram_heatmap()          Optical z-scatter + histogram inset
  - plot_2panel_optical_contours()             Plain optical vs. optical+contours
  - plot_3panel_optical_subclusters_figure()   3-panel: optical, contours, regions
  - plot_combined_4panel_figure()              2x2 publication composite
  - plot_subcluster_regions_and_histograms()   Stacked histograms over regions panel
  - plot_gmm_histogram()                       Field/cluster z hist + GMM overlays
  - plot_stacked_velocity_histograms()         Stacked per-subcluster velocity hists

Data products (written via finalize_figure to cluster.image_path / save_path):
  - subcluster_regions.pdf                  Members + region arcs
  - subcluster_z_scatter_{vert,hor}.pdf     Redshift overlay + regions (2-panel)
  - stacked_redshifts.pdf                   Stacked per-subcluster z histograms
  - redshifts_hist_hmap.pdf                 Redshift heatmap + histogram inset
  - 2panel_optical_contours_{vert,hor}.pdf  Optical vs. optical+contours
  - cluster_3panel_{vert,hor}.pdf           Optical / contours / regions (3-panel)
  - combined_4panel.pdf                     2x2 publication composite
  - subcluster_histograms.pdf               Histograms over spatial-regions panel
  - gmm_histogram.pdf                       GMM-overlaid redshift histogram
  - velocity_histograms.pdf                 Stacked velocity histograms

Requirements:
  - astropy, scipy, matplotlib, numpy, pandas

Notes:
  - Higher-level panels delegate to the single-panel plotters and pass shared
    fig/ax objects, so namespaced **kwargs (density_*, xray_*, scalebar_*,
    subcluster_*) flow through to the underlying overlay calls.
  - _xray_or_none() lets optical-only runs skip X-ray contours gracefully;
    _get_optical() lazily fetches the optical cutout via io.images.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.axes as maxes
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, FormatStrFormatter
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.axes_grid1 import make_axes_locatable

from astropy.io import fits
from astropy.wcs import WCS
import scipy.stats
from itertools import cycle

from cluster_pipeline.plotting.common import finalize_figure
from cluster_pipeline.plotting.optical import plot_optical
from cluster_pipeline.plotting.arcs import plot_bcg_region_arcs
from cluster_pipeline.utils import pop_prefixed_kwargs


def _get_optical(cluster):
    """Get optical image path, using io.images if needed."""
    from cluster_pipeline.io.images import get_optical_image
    return get_optical_image(cluster, cluster.fov)


def _xray_or_none(cluster):
    """Return the cluster's X-ray image path if one exists, else None.

    Resolves the official product first, then any cached archival image
    (never fetches). Lets optical-only runs skip X-ray contour overlays
    gracefully.
    """
    from cluster_pipeline.xray.archives import resolve_xray_file
    return resolve_xray_file(cluster, fetch=False, verbose=False)


# -- Figures and Plots --
def plot_subcluster_members_and_regions(
    cluster,
    subclusters,
    spec_groups,
    combined_configs=None,
    spec_groups_combined=None,
    phot_groups=None,
    phot_groups_combined=None,
    fig=None,
    ax=None,
    legend_loc='upper right',
    combined_indices=None,
    show_legend=True,
    show_plots=True,
    save_plots=False,
    save_path=None,
    **kwargs
):
    """
    Plot subcluster member galaxies and bisector-defined region arcs on a WCS optical image.

    Parameters
    ----------
    cluster : Cluster
        Cluster object (must provide .get_optical_image(), .xray_file, .phot_file(), .bcg_file).
    subclusters : list[Subcluster]
        Subcluster objects defining regions, colors, and member data.
    spec_groups : list of pd.DataFrame
        Each DataFrame contains spectroscopic members for a subcluster.
    phot_groups : list of pd.DataFrame, optional
        Each DataFrame contains photometric members for a subcluster (if available).
    fig : matplotlib.figure.Figure, optional
        Existing figure to plot on. Created if None.
    ax : matplotlib.axes.Axes, optional
        Existing axes to plot on. Created if None.
    legend_loc : str, optional
        Legend location [default: 'upper right'].
    show_legend : bool, optional
        Whether to display the legend [default: True].
    show_plots : bool, optional
        Whether to display the plot with plt.show() [default: True].
    save_plots : bool, optional
        Whether to save the plot [default: False].
    save_path : str or None, optional
        Path or directory for saving figure if save_plots is True.
    **kwargs :
        Passed to region arc plotting and scatter plotting (e.g., linewidths).

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object.
    ax : matplotlib.axes.Axes
        Axes with plotted subclusters and regions.
    """
    from cluster_pipeline.subclusters.geometry import get_bisectors, build_bcg_signatures

    subcluster_kwargs = pop_prefixed_kwargs(kwargs, 'subcluster')

    if combined_configs is not None:
        colors = [sub.color for sub in combined_configs]
        legend_subs = combined_configs
    else:
        colors = [sub.color for sub in subclusters]
        legend_subs = subclusters

    if spec_groups_combined is not None:
        spec_groups = spec_groups_combined
    if phot_groups_combined is not None:
        phot_groups = phot_groups_combined

    optical_image_file = _get_optical(cluster)

    # Load WCS
    with fits.open(optical_image_file) as hdul:
        wcs_optical = WCS(hdul[0].header, naxis=2)

    # Set up fig/ax
    if ax is None:
        fig = plt.figure(figsize=(7, 7)) if fig is None else fig
        ax = fig.add_subplot(111, projection=wcs_optical)

    fig, ax = plot_optical(
        optical_image_file,
        cluster=cluster,
        fig=fig, ax=ax,
        show_plots=False,
        save_plots=False,
        xray_fits_file=_xray_or_none(cluster),
        photometric_file=cluster.get_phot_file(),
        bcg_file=cluster.bcg_file,
        **subcluster_kwargs
    )

    # Subcluster member points
    scatter_handles = []
    labels = []
    for i, spec in enumerate(spec_groups):
        color = colors[i] if colors[i] is not None else f"C{i}"
        sc1 = ax.scatter(spec['RA'], spec['Dec'], s=12,
                         edgecolors=color, facecolors=color, linewidths=1.2, zorder=11,
                         transform=ax.get_transform('icrs'))
        scatter_handles.append(sc1)
        # Use the subcluster's display_label so panel-specific labels
        # (e.g. "1a", "1b") flow through from config.yaml
        sub_label = legend_subs[i].display_label if i < len(legend_subs) else str(i + 1)
        labels.append(f"Subcluster {sub_label}")
        if phot_groups is not None:
            phot = phot_groups[i]
            ax.scatter(phot['RA'], phot['Dec'], s=12,
                        edgecolors=color, facecolors=color, linewidths=1.2, zorder=11,
                        transform=ax.get_transform('icrs'))

    # Subcluster region arcs
    bisectors = get_bisectors(subclusters)
    bcg_signatures = build_bcg_signatures(subclusters, bisectors)
    plot_bcg_region_arcs(
        ax,
        subclusters,
        bisectors,
        bcg_signatures,
        combined_indices=combined_indices,
        transform=ax.get_transform('icrs'),
        **kwargs
    )

    if show_legend:
        legend = ax.legend(handles=scatter_handles, labels=labels, loc=legend_loc, fontsize=12, frameon=True)
        legend.set_zorder(20)

    plt.tight_layout()
    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots, filename="subcluster_regions.pdf")

    return fig, ax

def plot_redshift_and_subclusters_figure(
    cluster,
    subclusters,
    spec_groups,
    phot_groups,
    combined_indices=None,
    combined_configs=None,
    spec_groups_combined=None,
    phot_groups_combined=None,
    fig=None, ax1=None, ax2=None,
    legend_loc='upper right',
    legend_loc_top=None,
    legend_loc_bottom=None,
    show_plots=True,
    save_plots=False,
    save_path=None,
    layout='vertical',   # 'vertical' (default) or 'horizontal'
    **kwargs
):
    """
    Plot a two-panel figure showing:
        1. Redshift-selected cluster members overlaid on the optical image (with X-ray and density contours).
        2. Subcluster assignments, with member galaxies and bisector-defined region arcs.

    Optionally arranges panels horizontally or vertically.
    Parameters
    ----------
    cluster : Cluster
        Cluster object (must have .spec_file, .xray_file, .phot_file(), .bcg_file, etc.)
    subclusters : list[Subcluster]
        Subcluster objects defining regions, colors, and member data.
    spec_groups, phot_groups : list of pd.DataFrame
        List of DataFrames with cluster member galaxies for each subcluster (matched in order to subclusters).
    fig, ax1, ax2 : optional
        Optionally provide pre-existing Figure and Axes.
    legend_loc : str
        Location for the subcluster legend on the lower panel.
    show_plots, save_plots : bool
        Whether to display or save the plot.
    save_path : str or None
        Path to save the figure (if save_plots is True).
    **plot_kwargs :
        Any extra keyword arguments are passed to downstream plotting functions, including:
            - density_contour options
            - xray_contour options
            - colorbar options
            - region arc options
            - etc.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax1, ax2 : matplotlib.axes.Axes
        The axes for the two panels.
    sc : PathCollection
        The redshift scatter artist from ax1 (for colorbar).

    """
    from cluster_pipeline.plotting.xray import plot_redshift_overlay

    if legend_loc_bottom is None:
        legend_loc_bottom = legend_loc
    if legend_loc_top is None:
        legend_loc_top = legend_loc

    optical_image_file = _get_optical(cluster)

    # -- Load optical images and WCS --
    with fits.open(optical_image_file) as hdul:
        wcs_optical = WCS(hdul[0].header, naxis=2)


    colorbar = False
    # -- Setup figure and axes --
    if ax1 is None and ax2 is None:
        if layout == 'horizontal':
            fig = plt.figure(figsize=(16, 8))
            gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.01)
            ax2 = fig.add_subplot(gs[0], projection=wcs_optical)  # left: subclusters
            ax1 = fig.add_subplot(gs[1], projection=wcs_optical, sharey=ax2)  # right: redshift overlay
        else:
            fig = plt.figure(figsize=(8, 12))
            gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.08)
            ax1 = fig.add_subplot(gs[0], projection=wcs_optical)  # top: redshift overlay
            ax2 = fig.add_subplot(gs[1], projection=wcs_optical, sharex=ax1)
        colorbar = True

    # ---------------- Top Panel: Optical image with scalebar and legend ----------------

    fig, ax1, sc = plot_redshift_overlay(
                                        optical_image_file=optical_image_file,
                                        spectroscopy_file=cluster.spec_file,
                                        cluster=cluster,
                                        ax=ax1, fig=fig,
                                        z_low=cluster.z_min, z_high=cluster.z_max,
                                        xray_fits_file=_xray_or_none(cluster),
                                        photometric_file=cluster.get_phot_file(),
                                        bcg_file=cluster.bcg_file,
                                        show_plots=False,
                                        save_plots=False,
                                        save_path=None,
                                        colorbar=False,
                                        density_linewidth = 0.5,
                                        xray_linewidth = 0.5,
                                        legend_loc=legend_loc_top,
                                        **kwargs
)


    if layout == 'horizontal':
        ax1.tick_params(axis='y', labelleft=False)
    else:
        ax1.tick_params(axis='x', labelbottom=False)

    # -- Colorbar placement --
    if colorbar:
        pos = ax1.get_position()
        if layout == 'horizontal':
            # Colorbar to right of ax1 (right panel)
            cbar_ax = fig.add_axes([pos.x1, pos.y0 + 0.02, 0.025, pos.height + 0.02])
        else:
            # Colorbar to right of ax1 (top panel)
            cbar_ax = fig.add_axes([pos.x1 + 0.05, pos.y0 + 0.022, 0.04, pos.height + 0.058])
        cbar = fig.colorbar(sc, cax=cbar_ax)
        cbar.set_label("Redshift (z)")
        cbar.locator = MaxNLocator(nbins=5)
        cbar.formatter = FormatStrFormatter('%.3f')
        cbar.update_ticks()


    # ----- Bottom Panel: Subcluster members and regions -----
    fig, ax2 = plot_subcluster_members_and_regions(
                                    cluster=cluster,
                                    subclusters=subclusters,
                                    combined_configs=combined_configs,
                                    spec_groups=spec_groups,
                                    phot_groups=phot_groups,
                                    spec_groups_combined=spec_groups_combined,
                                    phot_groups_combined=phot_groups_combined,
                                    combined_indices=combined_indices,
                                    fig=fig, ax=ax2,
                                    legend_loc="upper right",
                                    show_plots=False,
                                    save_plots=False,
                                    save_path=os.path.join(cluster.image_path, "subcluster_map.pdf"),
                                    **kwargs
    )


    if layout == 'horizontal':
        fig.subplots_adjust(wspace=0.04, left=0.09, right=0.88, top=0.96, bottom=0.09)
    else:
        fig.subplots_adjust(hspace=0.08, top=0.96, bottom=0.07, left=0.08, right=0.95)


    suffix = "_hor" if layout == "horizontal" else "_vert"
    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots, filename=f"subcluster_z_scatter{suffix}.pdf")

    return fig, ax1, ax2, sc

def plot_stacked_redshift_histograms(
    cluster,
    subclusters,
    spec_groups,
    bins=24,
    combined_color='darkorange',
    show_plots=True,
    save_plots=False,
    save_path=None
):
    """
    Plot vertically stacked redshift histograms for each subcluster, with velocity dispersion annotations
    and a combined redshift histogram for all subclusters, plus a zoomed-in histogram of all redshifts
    in a broader range. All histograms share consistent axes for direct comparison.

    Also outputs a LaTeX table of velocity dispersions for each subcluster and a stacked velocity histogram.

    Parameters
    ----------
    cluster : Cluster
        Cluster object with necessary metadata (spec_file, z_min, z_max, etc).
    subclusters : list[Subcluster]
        Subcluster objects (color, label, and primary_bcg.z used for annotations).
    spec_groups : list of pd.DataFrame
        Each DataFrame contains spectroscopic members for a subcluster (must include 'z').
    bins : int, optional
        Number of bins for histograms [default: 24].
    combined_color : str, optional
        Color for combined histogram [default: 'darkorange'].
    show_plots : bool, optional
        If True, display the figure [default: True].
    save_plots : bool, optional
        If True, save the figure as PDF [default: False].
    save_path : str, optional
        Path or directory for saving figure. If a directory, will be saved as "stacked_redshifts.pdf".

    Returns
    -------
    None
        Displays and/or saves the plot.
    """
    from cluster_pipeline.subclusters.statistics import analyze_group

    # Load spectroscopic data
    spec_df = pd.read_csv(cluster.spec_file)
    z = spec_df['z'].values

    # Prepare data per subcluster
    colors = [sub.color for sub in subclusters]
    group_stats = analyze_group(subclusters)

    # Convert to the list format used by plotting code
    z_data = []
    vel_data = []
    for sub in subclusters:
        stats = group_stats.get(sub.label, {})
        z_vals = stats.get("z_vals", np.array([]))
        z_data.append(z_vals)
        vels = stats.get("velocities", np.array([]))
        z_mean = stats.get("z_mean", 0.0)
        sigma_v = stats.get("sigma_v", 0.0)
        vel_data.append((vels, z_mean, sigma_v))

    # Filter redshifts
    z_low = 0.0
    z_high = 1.5
    cluster_low = cluster.z_min
    cluster_high = cluster.z_max

    mask = (z_low < z) & (z < z_high)
    z_subset = z[mask].reshape(-1, 1)
    z_inset_mask = (z > cluster_low) & (z < cluster_high)
    z_inset = z[z_inset_mask]
    # Format figure
    n_subclusters = len(z_data)
    all_z = np.concatenate(z_data)
    zmin, zmax = all_z.min(), all_z.max()

    hist_bins = np.linspace(zmin, zmax, bins)

    # Get max count for each histogram
    y_max_list = []
    for z_vals in z_data:
        counts, _ = np.histogram(z_vals, bins=hist_bins)
        y_max_list.append(counts.max())

    y_max_list = [2 if x == 1 else x for x in y_max_list] # Prevent 1-member panels from collapsing

    # Reverse the order to plot Subcluster 1 on top
    z_data = z_data[::-1]
    vel_data = vel_data[::-1]
    y_max_list = y_max_list[::-1]
    colors = colors[::-1]
    subclusters = subclusters[::-1]

    # For the combined plot
    combined_counts, _ = np.histogram(all_z, bins=hist_bins)
    y_max_combined = combined_counts.max()

    ratio = y_max_list / y_max_combined
    ratio = ratio.tolist()
    height_ratios = ratio + [1.0, 1.0]

    # Figure size scales with number of subclusters
    fig_height = 5 + 5 * n_subclusters / 3


    fig = plt.figure(figsize=(6, fig_height), constrained_layout=True)
    gs = fig.add_gridspec(n_subclusters + 2, 1, height_ratios=height_ratios)
    axes = [fig.add_subplot(gs[i]) for i in range(n_subclusters + 2)]



    # Subcluster histograms
    for i, (z_vals, (_, z_mean, sigma_v)) in enumerate(zip(z_data, vel_data)):
        color = colors[i]
        if color == 'white':
            color = 'gainsboro'
        z_bcg = subclusters[i].primary_bcg.z if subclusters[i].primary_bcg is not None else None

        ax = axes[i]
        ax.hist(z_vals, bins=hist_bins, color=color, edgecolor='black', alpha=1.0)
        ax.set_ylim(0, y_max_list[i] * 1.1)
        ax.set_xticks([])
        ax.tick_params(labelbottom=False)
        # Use consistent tick spacing, e.g., every 4.     #Probably a param option
        # ax.yaxis.set_major_locator(MultipleLocator(4))
        ax.set_xlim(hist_bins[0]-0.002, hist_bins[-1]+0.002)


        # Hide the '0' label, but keep the tick
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: '' if x == 0 else f'{int(x)}'))

        # Plot mean redshift line
        ax.axvline(z_mean, color='black', linestyle='-', lw=1.6, label=f'$\\bar{{z}}$= {z_mean:.5f}')

        # Plot BCG redshift line if available
        if z_bcg is not None:
            ax.axvline(z_bcg, color='tab:red', linestyle='-', lw=1.6, label=f'BCG {subclusters[i].label}')

        ax.yaxis.set_major_locator(MaxNLocator(integer=True))


        ax.annotate(
                f"Subcluster {n_subclusters - i}\nN = {len(z_vals)}\n$\\sigma_v$ = {sigma_v:.0f} km/s",
                xy=(0, 1), xycoords='axes fraction',  # top-left corner of Axes
                xytext=(6, -6), textcoords='offset points',  # shift right and down
                ha='left', va='top',
                fontsize=10,
                bbox=dict(facecolor='white', edgecolor='gray', alpha=0.7)
                )


        ax.legend(loc='upper right', fontsize=10, frameon=True, framealpha=0.8)

    fig.get_layout_engine().set(hspace=0.0, h_pad =0.0)

    # Combined histogram
    ax_comb = axes[-2]
    ax_comb.hist(all_z, bins=hist_bins, color=combined_color, edgecolor='black', alpha = 1.0)

    ax_comb.set_ylim(0, y_max_combined * 1.1)

    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_comb.xaxis.set_major_locator(MultipleLocator(0.005))
    ax_comb.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax_comb.tick_params(axis='x', which='major', pad=6)
    ax_comb.set_xlabel(' ',fontsize=6)

    colors = colors[::-1]
    subclusters = subclusters[::-1]


    for i in range(n_subclusters):
        sub = subclusters[i]
        z_bcg = sub.primary_bcg.z if sub.primary_bcg is not None else None
        color = colors[i]
        if color == 'white':
            color = 'gainsboro'
        if z_bcg is not None:
            ax_comb.axvline(z_bcg, color=color, linestyle='-', lw=1.6, label=f'BCG {sub.label}')


    ax_comb.annotate(
                f"All Subclusters\nN = {len(all_z)}",
                xy=(0, 1), xycoords='axes fraction',  # top-left corner of Axes
                xytext=(6, -6), textcoords='offset points',  # shift right and down
                ha='left', va='top',
                fontsize=10,
                bbox=dict(facecolor='white', edgecolor='gray', alpha=0.7)
                )


    ax_comb.set_xlim(hist_bins[0]-0.002, hist_bins[-1]+0.002)
    ax_comb.legend(loc='upper right', fontsize=10, frameon=True, framealpha=0.8)

    fig.supylabel("Galaxy Counts", fontsize=16)
    axes[0].set_title(" ", fontsize=6)

    ax_all_z = axes[-1]

    # Histogram of redshifts in zoom region
    ax_all_z.hist(z_subset, bins=80, density=False, alpha=0.6, color='b', edgecolor='black')
    ax_all_z.set_xlim(z_low, z_high)
    ax_all_z.set_xlabel('Redshift (z)')

    # Inset for cluster members
    axins = inset_axes(ax_all_z, width=1.5, height=1.5, loc='upper right', borderpad=1.5)

    axins.hist(z_inset, bins=12, color='darkorange', edgecolor='black')
    axins.set_title("Cluster Members", fontsize=10)
    axins.tick_params(labelsize=8)
    axins.set_xlabel('z', fontsize=9)
    axins.set_ylabel('Counts', fontsize=9)
    axins.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}"))
    axins.yaxis.set_major_locator(MaxNLocator(integer=True))

    fig.canvas.draw() # Need to draw before making connection lines

    # Connection lines
    main_xlim = (cluster_low, cluster_high)
    main_ylim = ax_all_z.get_ylim()
    inset_xlim = axins.get_xlim()
    inset_ylim = axins.get_ylim()


    con1 = ConnectionPatch(xyA=(main_xlim[0], main_ylim[0]), coordsA=ax_all_z.transData,
                        xyB=(inset_xlim[0], inset_ylim[0]), coordsB=axins.transData,
                        color='gray', linewidth=1,zorder=3)
    con2 = ConnectionPatch(xyA=(main_xlim[1], main_ylim[0]), coordsA=ax_all_z.transData,
                        xyB=(inset_xlim[1], inset_ylim[0]), coordsB=axins.transData,
                        color='gray', linewidth=1,zorder=3)

    for con in [con1, con2]:
        ax_all_z.add_artist(con)


    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots, filename="stacked_redshifts.pdf")

    plot_stacked_velocity_histograms(vel_data,color=colors,show_plots=show_plots, save_plots=save_plots)

def plot_redshift_histogram_heatmap(cluster, legend_loc="lower right", fig=None, ax1=None, ax2=None, legend_loc_bottom=None, show_plots=True, save_plots=False, save_path=None, cmap="viridis", **kwargs):
    """Two-panel redshift figure: spec-member overlay (bottom) + redshift histogram (top).

    The bottom panel is the optical image with spectroscopic members overlaid and
    color-coded by redshift (via ``plot_redshift_overlay``); the top panel is the
    redshift histogram with a zoom inset on the cluster z-range. Saved as
    ``redshifts_hist_hmap.pdf`` via ``finalize_figure``.

    Parameters
    ----------
    cluster : Cluster
        Provides the optical image, spectroscopic catalog, BCGs, and z-range.
    legend_loc : str, optional
        Legend location for the overlay panel. [default: "lower right"]
    fig, ax1, ax2 : matplotlib objects, optional
        Existing figure / bottom (overlay) axis / top (histogram) axis. If both
        ``ax1`` and ``ax2`` are None, a new two-panel figure is created.
    legend_loc_bottom : str, optional
        Legend location for the bottom panel; defaults to ``legend_loc``.
    show_plots, save_plots : bool, optional
        Whether to display / save the figure. [defaults: True / False]
    save_path : str or None, optional
        Directory or file path for the saved figure.
    cmap : str, optional
        Colormap for the redshift-coded scatter. [default: "viridis"]
    **kwargs
        Forwarded namespaced plotting overrides (e.g. ``density_*``, ``xray_*``).
    """
    from cluster_pipeline.plotting.xray import plot_redshift_overlay

    if legend_loc_bottom is None:
        legend_loc_bottom = legend_loc

    optical_image_file = _get_optical(cluster)

    # -- Load optical images and WCS --
    with fits.open(optical_image_file) as hdul:
        wcs_optical = WCS(hdul[0].header, naxis=2)


    colorbar = False
    # -- Setup figure and axes --
    if ax1 is None and ax2 is None:
        fig = plt.figure(figsize=(6, 9))
        gs = fig.add_gridspec(2, 1, height_ratios=[0.52, 1], hspace=0.32)
        ax1 = fig.add_subplot(gs[1], projection=wcs_optical)  # bottom: redshift overlay
        ax2 = fig.add_subplot(gs[0]) # top: histogram
        # fig.subplots_adjust(top=0.94, bottom=0.07, left=0.11, right=0.97)
        # fig.subplots_adjust(top=0.96, bottom=0.1, left=0.15, right=0.97)

        colorbar = True

    # ---------------- Bottom Panel: Optical image with scalebar and legend ----------------

    fig, ax1, handles, labels, sc = plot_redshift_overlay(
                                        optical_image_file=optical_image_file,
                                        spectroscopy_file=cluster.spec_file,
                                        cluster=cluster,
                                        ax=ax1, fig=fig,
                                        z_low=cluster.z_min, z_high=cluster.z_max,
                                        xray_fits_file=_xray_or_none(cluster),
                                        photometric_file=cluster.get_phot_file(),
                                        bcg_file=cluster.bcg_file,
                                        scatter_cmap=cmap,
                                        show_legend=False,
                                        show_plots=False,
                                        save_plots=False,
                                        save_path=None,
                                        colorbar=False,
                                        density_linewidth = 0.8,
                                        xray_linewidth = 0.8,
                                        legend_loc=legend_loc_bottom,
    )


    ax1.set_aspect('equal')
    legend = ax1.legend(handles=handles, labels=labels, loc=legend_loc, fontsize=10, frameon=True)
    legend.set_zorder(200)

    fig.subplots_adjust(top=0.98, bottom=0.1, left=0.2, right=0.94)

    # Load spectroscopic data
    spec_df = pd.read_csv(cluster.spec_file)
    z = spec_df['z'].values

    # Filter redshifts
    z_low = 0.0
    z_high = 1.5
    cluster_low = cluster.z_min
    cluster_high = cluster.z_max

    mask = (z_low < z) & (z < z_high)
    z_subset = z[mask].reshape(-1, 1)
    z_inset_mask = (z > cluster_low) & (z < cluster_high)
    z_inset = z[z_inset_mask]
    # Colormap for inset histogram
    cmap = plt.get_cmap(cmap)

    zmin_cluster = np.min(z_inset)
    zmax_cluster = np.max(z_inset)

    # Normalize all to the histogram range
    norm_hist = mpl.colors.Normalize(vmin=zmin_cluster, vmax=zmax_cluster)
    color_location=zmin_cluster + (zmax_cluster - zmin_cluster)/4
    hist_color = cmap(norm_hist(color_location))


    # Full histogram of redshifts
    ax2.hist(z_subset, bins=80, density=False, alpha=1, color=hist_color, edgecolor='black')

    ax2.set_xlim(z_low, z_high)
    ax2.set_xlabel('Redshift (z)', labelpad=8)
    ax2.set_ylabel('Galaxy Counts', labelpad=36)


    pos = ax1.get_position()
    ax2.set_position([pos.x0, ax2.get_position().y0, pos.width, ax2.get_position().height])

    # Inset for cluster members
    axins = inset_axes(ax2, width=1.5, height=1.5, loc='upper right', borderpad=1.5)

    # Plot the histogram and get patches
    h = axins.hist(z_inset, bins=12, edgecolor='black')

    # Color each bar
    bin_centers = 0.5 * (h[1][:-1] + h[1][1:])
    colors = cmap(norm_hist(bin_centers))
    for patch, color in zip(h[2], colors):
        patch.set_facecolor(color)

    axins.set_title("Cluster Members", fontsize=10)
    axins.tick_params(labelsize=8)
    axins.set_xlabel('z', fontsize=9)
    axins.set_ylabel('Counts', fontsize=9)
    axins.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}"))
    axins.yaxis.set_major_locator(MaxNLocator(integer=True))

    fig.canvas.draw() # Need to draw before making connection lines

    # Connection lines
    main_xlim = (cluster_low, cluster_high)
    main_ylim = ax2.get_ylim()
    inset_xlim = axins.get_xlim()
    inset_ylim = axins.get_ylim()


    con1 = ConnectionPatch(xyA=(main_xlim[0], main_ylim[0]), coordsA=ax2.transData,
                        xyB=(inset_xlim[0], inset_ylim[0]), coordsB=axins.transData,
                        color='gray', linewidth=1,zorder=3)
    con2 = ConnectionPatch(xyA=(main_xlim[1], main_ylim[0]), coordsA=ax2.transData,
                        xyB=(inset_xlim[1], inset_ylim[0]), coordsB=axins.transData,
                        color='gray', linewidth=1,zorder=3)

    for con in [con1, con2]:
        ax2.add_artist(con)

    # -- Colorbar: anchored to ax1 via make_axes_locatable so it stays in the layout --
    if colorbar:
        divider = make_axes_locatable(ax1)
        cbar_ax = divider.append_axes("top", size="3%", pad="8%", axes_class=maxes.Axes)
        cbar = fig.colorbar(sc, cax=cbar_ax, orientation='horizontal')
        cbar_ax.xaxis.set_ticks_position('top')
        cbar_ax.xaxis.set_label_position('top')
        cbar.locator = MaxNLocator(nbins=5)
        cbar.formatter = FormatStrFormatter('%.3f')
        cbar.update_ticks()

    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots,
                    filename="redshifts_hist_hmap.pdf", bbox_inches=None)


def plot_2panel_optical_contours(
        cluster,
        subclusters,
        fig=None, ax1=None, ax2=None,
        legend_loc='upper right',
        show_plots=True,
        save_plots=False,
        save_path=None,
        layout='vertical',
        **kwargs
):
    """
    Plot a two-panel figure showing:
        1. Optical image, with no overlays.
        2. Optical image with xray and density contours.

    Optionally arranges panels horizontally or vertically.
    Parameters
    ----------
    cluster : Cluster
        Cluster object (must have .spec_file, .xray_file, .phot_file(), .bcg_file, etc.)
    subclusters : list[Subcluster]
        Subcluster objects (reserved for future use).
    fig, ax1, ax2 : optional
        Optionally provide pre-existing Figure and Axes.
    legend_loc : str
        Location for the subcluster legend on the upper/ left panel.
    show_plots, save_plots : bool
        Whether to display or save the plot.
    save_path : str or None
        Path to save the figure (if save_plots is True).
    **plot_kwargs :
        Any extra keyword arguments are passed to downstream plotting functions, including:
            - density_contour options
            - xray_contour options
            - colorbar options
            - region arc options
            - etc.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax1, ax2 : matplotlib.axes.Axes
        The axes for the two panels.
    """


    optical_image_file = _get_optical(cluster)

    # -- Load optical images and WCS --
    with fits.open(optical_image_file) as hdul:
        wcs_optical = WCS(hdul[0].header, naxis=2)

    # -- Setup figure and axes --
    if ax1 is None and ax2 is None:
        if layout == 'horizontal':
            fig = plt.figure(figsize=(14, 8))
            gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.01)
            ax1 = fig.add_subplot(gs[0], projection=wcs_optical)  # left: optical
            ax2 = fig.add_subplot(gs[1], projection=wcs_optical, sharey=ax1)  # right: contours
        else:
            fig = plt.figure(figsize=(6, 10.5))
            gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.02)
            ax1 = fig.add_subplot(gs[0], projection=wcs_optical)  # top: optical
            ax2 = fig.add_subplot(gs[1], projection=wcs_optical, sharex=ax1)  # bottom: contours

    # ---------------- Top (Left) Panel: Optical image with scalebar and legend ----------------

    fig, ax1 = plot_optical(
        optical_image_file,
        cluster=cluster,
        fig=fig, ax=ax1,
        show_plots=False,
        save_plots=False,
        legend_loc=legend_loc,
        **kwargs
    )


    if layout == 'horizontal':
        ax2.tick_params(axis='y', labelleft=False)
    else:
        ax1.tick_params(axis='x', labelbottom=False)



    # ----- Bottom (Right) Panel: Optical image with contours -----

    fig, ax2, handles, labels = plot_optical(
        optical_image_file,
        cluster=cluster,
        fig=fig, ax=ax2,
        show_plots=False,
        save_plots=False,
        xray_fits_file=_xray_or_none(cluster),
        photometric_file=cluster.get_phot_file(),
        bcg_file=cluster.bcg_file,
        show_legend=False,
        show_scalebar=False,
        **kwargs
    )
    legend = ax1.legend(handles=handles, labels=labels, loc=legend_loc, fontsize=10, frameon=True)
    legend.set_zorder(20)

    if layout == 'horizontal':
        fig.subplots_adjust(wspace=0.04, left=0.09, right=0.92, top=0.96, bottom=0.09)
    else:
        fig.subplots_adjust(hspace=0.08, top=0.98, bottom=0.1, left=0.2, right=0.94)


    suffix = "_hor" if layout == "horizontal" else "_vert"
    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots, filename=f"2panel_optical_contours{suffix}.pdf")

    return fig, ax1, ax2

def plot_3panel_optical_subclusters_figure(
    cluster,
    subclusters,
    spec_groups,
    phot_groups,
    combined_configs=None,
    spec_groups_combined=None,
    phot_groups_combined=None,
    combined_indices=None,
    fig=None,
    axes=None,
    layout='vertical',
    show_legend=True,
    legend_loc='upper right',
    show_plots=True,
    save_plots=False,
    save_path=None,
    **kwargs
):
    """
    Plot a 3-panel figure (vertical or horizontal) for cluster images, using custom plot_optical overlays.

    Panels:
        1. Plain optical image (with optional overlays if provided via kwargs)
        2. Optical image + overlays (returns handles/labels for legend)
        3. Optical image + overlays (for regions, contours, etc)

    Parameters
    ----------
    cluster : Cluster
        Cluster object (must provide .get_optical_image(), .xray_file, .phot_file(), .bcg_file).
    subclusters : list[Subcluster]
        Subcluster objects defining regions, colors, and member data.
    fig : matplotlib.figure.Figure, optional
        Existing Figure object to use (otherwise created).
    axes : list of Axes or None
        Existing list of axes [ax1, ax2, ax3] (otherwise created).
    layout : str, optional
        'vertical' (default) or 'horizontal' for 3-panel arrangement.
    show_legend : bool, optional
        Whether to show legend on panel 2 [default: True].
    legend_loc : str, optional
        Legend location for panel 2 [default: 'upper right'].
    show_plots : bool, optional
        Whether to display the plot [default: True].
    save_plots : bool, optional
        Whether to save the plot [default: False].
    save_path : str or None, optional
        Path or directory to save the figure if save_plots is True.
    **kwargs :
        Passed to all plot_optical calls (xray, bcg, contour, etc).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    axes : list of matplotlib.axes.Axes
        List of axes [ax1, ax2, ax3].
    handles, labels : list, list
        Scatter handles/labels from panel 2 for legend building.
    """


    optical_image_file = _get_optical(cluster)

    # -- Load WCS for axis projection
    with fits.open(optical_image_file) as hdul:
        wcs_optical = WCS(hdul[0].header, naxis=2)

    # Figure/axes setup
    if axes is not None and len(axes) == 3:
        ax1, ax2, ax3 = axes
    else:
        if layout == 'horizontal':
            fig = plt.figure(figsize=(21, 7)) if fig is None else fig
            gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.07)
            ax1 = fig.add_subplot(gs[0], projection=wcs_optical)
            ax2 = fig.add_subplot(gs[1], projection=wcs_optical, sharey=ax1)
            ax3 = fig.add_subplot(gs[2], projection=wcs_optical, sharey=ax1)
        else:
            fig = plt.figure(figsize=(7, 18)) if fig is None else fig
            gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1], hspace=0.01)
            ax1 = fig.add_subplot(gs[0], projection=wcs_optical)
            ax2 = fig.add_subplot(gs[1], projection=wcs_optical, sharex=ax1)
            ax3 = fig.add_subplot(gs[2], projection=wcs_optical, sharex=ax1)
    axes = [ax1, ax2, ax3]

    # Panel 1: Plain (or minimally decorated) optical image
    fig, ax1 = plot_optical(
        optical_image_file,
        cluster=cluster,
        fig=fig, ax=ax1,
        show_plots=False,
        save_plots=False,
        **kwargs
    )

    # Panel 2: Optical + overlays, return handles/labels
    fig, ax2, handles, labels = plot_optical(
        optical_image_file,
        cluster=cluster,
        fig=fig, ax=ax2,
        show_plots=False,
        save_plots=False,
        xray_fits_file=_xray_or_none(cluster),
        photometric_file=cluster.get_phot_file(),
        bcg_file=cluster.bcg_file,
        show_legend=False,
        show_scalebar=False,
        **kwargs
    )

    if show_legend:
        leg = ax1.legend(handles=handles, labels=labels, loc=legend_loc, fontsize=10, frameon=True)
        leg.set_zorder(20)

    # Panel 3: Subcluster members and regions
    fig, ax3 = plot_subcluster_members_and_regions(
                                cluster=cluster,
                                subclusters=subclusters,
                                combined_configs=combined_configs,
                                spec_groups=spec_groups,
                                spec_groups_combined=spec_groups_combined,
                                phot_groups=phot_groups,
                                phot_groups_combined=phot_groups_combined,
                                combined_indices=combined_indices,
                                fig=fig, ax=ax3,
                                legend_loc="upper right",
                                show_plots=False,
                                save_plots=False,
                                save_path=None,
                                subcluster_show_scalebar=False,
                                **kwargs
    )
    if layout == 'horizontal':
        ax2.tick_params(axis='y', labelleft=False)
        ax3.tick_params(axis='y', labelleft=False)
    else:
        ax1.tick_params(axis='x', labelbottom=False)
        ax2.tick_params(axis='x', labelbottom=False)

    # Adjust figure spacing
    if layout == 'horizontal':
        fig.subplots_adjust(wspace=0.01, hspace=0.01, top=0.95, bottom=0.1, left=0.08, right=0.98)
    else:
        fig.subplots_adjust(hspace=0.08, top=0.98, bottom=0.07, left=0.1, right=0.99)

    suffix = "_hor" if layout == "horizontal" else "_vert"
    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots, filename=f"cluster_3panel{suffix}.pdf")

    return fig, axes, handles, labels

def plot_combined_4panel_figure(
                        cluster,
                        subclusters,
                        spec_groups,
                        phot_groups,
                        combined_configs=None,
                        spec_groups_combined=None,
                        phot_groups_combined=None,
                        combined_indices=None,
                        legend_loc="upper left",
                        show_plots=True,
                        save_plots=False,
                        save_path=None
):
    """
    Plot a 2x2 figure with subcluster overlays, density/X-ray contours, and redshift information.

    The layout is as follows:
        - Top left:  Optical image with legend
        - Bottom left: Optical image with bcgs and contours
        - Top right:  Redshift-selected member heatmap
        - Bottom right: Subcluster region assignments and bisector arcs


    Parameters
    ----------
    cluster : Cluster
        Cluster object with necessary file references and metadata.
    subclusters : list[Subcluster]
        Subcluster objects defining regions, colors, and member data.
    spec_groups : list of pd.DataFrame
        List of spectroscopic member DataFrames for each subcluster.
    phot_groups : list of pd.DataFrame
        List of photometric member DataFrames for each subcluster.
    legend_loc : str, optional
        Legend location for overlays [default: 'upper left'].
    show_plots : bool, optional
        Whether to display the figure [default: True].
    save_plots : bool, optional
        Whether to save the figure to file [default: False].
    save_path : str or None, optional
        Path or directory to save the figure if save_plots is True.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created Figure object.

    Notes
    -----
    - Panels are created using `plot_2panel_optical_contours` and `plot_redshift_and_subclusters_figure`.
    """
    optical_image_file = _get_optical(cluster)

    # Load WCS
    with fits.open(optical_image_file) as hdul:
        wcs_optical = WCS(hdul[0].header, naxis=2)

    fig = plt.figure(figsize=(13.4, 12))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1], wspace=0.0, hspace=0.04)

    ax1 = fig.add_subplot(gs[0, 0], projection=wcs_optical)
    ax2 = fig.add_subplot(gs[1, 0], projection=wcs_optical)
    ax3 = fig.add_subplot(gs[0, 1], projection=wcs_optical)
    ax4 = fig.add_subplot(gs[1, 1], projection=wcs_optical)

    # LEFT COLUMN
    plot_2panel_optical_contours(
                                cluster=cluster,
                                subclusters=subclusters,
                                fig=fig, ax1=ax1, ax2=ax2,
                                legend_loc=legend_loc,
                                layout="vertical",
                                show_plots=False,
                                save_plots=False,
                                save_path=None
    )

    # RIGHT COLUMN
    _,_,_, sc= plot_redshift_and_subclusters_figure(
                                cluster=cluster,
                                subclusters=subclusters,
                                combined_configs=combined_configs,
                                spec_groups=spec_groups,
                                phot_groups=phot_groups,
                                spec_groups_combined=spec_groups_combined,
                                phot_groups_combined=phot_groups_combined,
                                combined_indices=combined_indices,
                                fig=fig, ax1=ax3, ax2=ax4,
                                legend_loc="lower left",
                                legend_loc_bottom="upper right",
                                show_plots=False,
                                save_plots=False,
                                save_path=None,
                                layout='vertical'
    )


    ax3.set_ylabel('')
    ax3.tick_params(axis='y', labelleft=False, pad=0)
    ax3.legend_.remove()

    ax4.set_ylabel('')
    ax4.tick_params(axis='y', labelleft=False, pad=0)


    fig.subplots_adjust(left=0.085, right=0.90)


    # After scatter plotted in ax3
    pos = ax3.get_position()
    cbar_ax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.015, pos.height])
    cbar = fig.colorbar(sc, cax=cbar_ax)
    cbar.set_label("Redshift (z)")
    cbar.locator = MaxNLocator(nbins=5)
    cbar.formatter = FormatStrFormatter('%.3f')
    cbar.update_ticks()


    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots, filename="combined_4panel.pdf")
    return fig

def plot_subcluster_regions_and_histograms(
    cluster,
    subclusters,
    spec_groups,
    phot_groups,
    spec_groups_combined=None,
    phot_groups_combined=None,
    combined_configs=None,
    combined_indices=None,
    legend_loc="upper right",
    show_plots=True,
    save_plots=False,
    save_path=None,
    **kwargs
):
    """
    Plot a stacked figure with subcluster redshift histograms and a spatial regions panel.

    This function creates a figure with N histogram panels (one per subcluster) showing the redshift
    distribution for each region, followed by a bottom panel that overlays subcluster member galaxies,
    region boundaries, and photometric members on the optical image of the cluster.

    - Histogram panel heights are scaled dynamically by galaxy count.


    Parameters
    ----------
    cluster : Cluster
        Cluster object with necessary metadata (spec_file, z_min, z_max, etc).
    subclusters : list[Subcluster]
        Subcluster objects (color, region_center, primary_bcg.z, display_label used for annotations).
    spec_groups : list of pd.DataFrame
        Each DataFrame contains spectroscopic members for a subcluster.
    phot_groups : list of pd.DataFrame
        Each DataFrame contains photometric members for a subcluster.
    legend_loc : str, optional
        Legend location for the spatial region panel [default: 'upper right'].
    show_plots : bool, optional
        Whether to display the plot [default: True].
    save_plots : bool, optional
        Whether to save the plot to file [default: False].
    save_path : str or None, optional
        Path or directory to save figure if save_plots is True.
    **kwargs :
        Additional arguments passed to region/member overlay plotting.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created Figure object.
    """
    from cluster_pipeline.subclusters.statistics import analyze_group

    active_subs = combined_configs if combined_configs is not None else subclusters
    colors = [sub.color for sub in active_subs]

    group_stats_local = analyze_group(active_subs)
    z_data = []
    vel_data = []
    for sub in active_subs:
        stats = group_stats_local.get(sub.label, {})
        z_vals = stats.get("z_vals", np.array([]))
        z_data.append(z_vals)
        vels = stats.get("velocities", np.array([]))
        z_mean = stats.get("z_mean", 0.0)
        sigma_v = stats.get("sigma_v", 0.0)
        vel_data.append((vels, z_mean, sigma_v))

    n_subclusters = len(z_data)
    hist_bins = np.linspace(min(np.concatenate(z_data)), max(np.concatenate(z_data)), 24)
    y_max_list = [np.histogram(zs, bins=hist_bins)[0].max() for zs in z_data]
    y_max_list = [2 if val == 1 else val for val in y_max_list]
    ratio = (np.array(y_max_list) * n_subclusters) / (sum(y_max_list) * 6)
    height_ratios = ratio.tolist() + [1]  # image panel taller

    fig = plt.figure(figsize=(6, 6.75 + n_subclusters))
    gs = GridSpec(n_subclusters + 1, 1, height_ratios=height_ratios, hspace=0.0)

    ax_list = [fig.add_subplot(gs[i]) for i in range(0, n_subclusters)]
    ax_img = fig.add_subplot(gs[-1], projection=WCS(fits.getheader(_get_optical(cluster), 0), naxis=2))

    # ---------------- Top Panels: Histograms ----------------
    for i, ax in enumerate(ax_list):
        zs = z_data[i]
        z_mean = vel_data[i][1]
        sigma_v = vel_data[i][2]
        color = colors[i] if colors[i] != 'white' else 'gainsboro'
        # Each histogram panel corresponds to active_subs[i] (combined/dominant list),
        # not subclusters[i] (the full list)
        sub = active_subs[i]
        primary = sub.primary_bcg
        z_bcg = primary.z if primary is not None else None
        bcg_label = primary.label if primary is not None else sub.label

        ax.hist(zs, bins=hist_bins, color=color, edgecolor='black')
        ax.axvline(z_mean, color='black', lw=1.5, linestyle='-', label=f"$\\bar{{z}}$ = {z_mean:.4f}")
        if z_bcg is not None:
            ax.axvline(z_bcg, color='tab:red', lw=1.5, linestyle='-', label=f"BCG {bcg_label}")
        ax.set_xlim(hist_bins[0]-0.002, hist_bins[-1]+0.002)
        ax.set_ylim(0, y_max_list[i]*1.1)
        ax.legend(fontsize=9, loc='upper right')
        ax.yaxis.set_major_locator(MultipleLocator(2))
        # ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax.annotate(f"Subcluster {sub.display_label}\nN = {len(zs)}\n$\\sigma_v$ = {round(sigma_v, -1):.0f} km/s",
                    xy=(0, 1), xycoords='axes fraction', xytext=(6, -6),
                    textcoords='offset points', ha='left', va='top',
                    fontsize=9, bbox=dict(facecolor='white', edgecolor='gray', alpha=0.7))
        if i < n_subclusters - 1:
            ax.tick_params(labelbottom=False)
            ax.set_xticks([])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: '' if x == 0 else f'{int(x)}'))
            ax.tick_params(axis='x', which='major', pad=0)
        else:
            ax.set_xlabel("Redshift (z)")


    # ---------------- Top Panel: Contours + Regions ----------------
    plot_subcluster_members_and_regions(
                                    cluster=cluster,
                                    subclusters=subclusters,
                                    combined_configs=combined_configs,
                                    spec_groups=spec_groups,
                                    spec_groups_combined=spec_groups_combined,
                                    phot_groups=phot_groups,
                                    phot_groups_combined=phot_groups_combined,
                                    fig=fig, ax=ax_img,
                                    legend_loc=legend_loc,
                                    combined_indices=combined_indices,
                                    show_plots=False,
                                    save_plots=False,
                                    save_path=os.path.join(cluster.image_path, "subcluster_map.pdf"),
                                    **kwargs
    )


    ax_img.set_xlabel('')
    ax_img.set_xticklabels([])
    ax_img.set_ylabel('Decl.')
    ax_img.set_xlabel('R.A.')
    ax_img.set_aspect('equal')
    ax_img.set_title(" ", fontsize=6)

    fig.subplots_adjust(top=0.96, bottom=0.02, left=0.2, right=0.94)
    # Get position of top and bottom histogram axes in figure coordinates
    bbox_top = ax_list[0].get_position()
    bbox_bot = ax_list[-1].get_position()

    # Compute center between top and bottom axes
    y_c = (bbox_top.y1 + bbox_bot.y0) / 2
    x_l = bbox_top.x0 - 0.16

    fig.text(x_l, y_c, "Galaxy Counts", va='center', ha='center', rotation='vertical')

    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots, filename="subcluster_histograms.pdf")
    return fig


# ====================================================================
# GMM and velocity diagnostic plots (moved from subclusters/statistics.py)
# ====================================================================

def plot_gmm_histogram(z, valid_gaussians, plot_total=True, bins=60, n_inset_max=4, show=True, fit_info=None, save_path=None, save_plots=True, show_plots=True):
    """Plot field/cluster redshift histogram with GMM overlays and subcluster insets.

    Parameters
    ----------
    z : array-like
        Redshift data for all galaxies (field or cluster region).
    valid_gaussians : list of tuples
        (z_low_fit, z_high_fit, mean, std, weight) for each subcluster.
    fit_info : dict or None
        If present, overlays total GMM fit using original BIC-selected model.
    plot_total : bool
        If True, overlay the total GMM fit.
    bins : int
        Number of bins for the main histogram.
    n_inset_max : int
        Maximum number of insets to show.
    save_path : str or None
        File path to save the figure.
    save_plots, show_plots : bool
        Plot display/save controls.

    Returns
    -------
    gaussian_colors : list[str]
        Colors assigned to each Gaussian component.
    """
    if len(z) == 0:
        print("No data to plot.")
        return

    z = np.asarray(z)
    fig, ax = plt.subplots(figsize=(14, 8))

    counts, bins_hist, _ = ax.hist(z, bins=bins, color='b', alpha=0.6, edgecolor='black', zorder=5)
    bin_width = bins_hist[1] - bins_hist[0]
    x = np.linspace(z.min(), z.max(), 1000)

    inset_info = []
    color_cycle = cycle(plt.rcParams['axes.prop_cycle'].by_key()['color'][1:])
    gaussian_colors = []
    for idx, (z_low_fit, z_high_fit, mean, std, weight) in enumerate(valid_gaussians):
        color = next(color_cycle)
        gaussian_colors.append(color)
        region_mask = (z > mean - 2 * std) & (z < mean + 2 * std)
        N_local = np.sum(region_mask)
        inset_info.append({'idx': idx, 'N_local': N_local, 'mean': mean})
        gaussian = scipy.stats.norm.pdf(x, mean, std) * N_local * bin_width
        ax.plot(x, gaussian, linestyle='dashed', linewidth=2, color=color, zorder=7,
                label=f"SC {idx+1}: z={mean:.3f}, $\\sigma$={std:.4f}, N={N_local}")

    if plot_total and fit_info is not None:
        total_gmm = np.zeros_like(x)
        for mean, std, weight in zip(fit_info['means'], fit_info['stds'], fit_info['weights']):
            total_gmm += scipy.stats.norm.pdf(x, mean, std) * weight * len(z) * bin_width
        ax.plot(x, total_gmm, color='grey', alpha=0.7, lw=2, zorder=6, label="Total GMM Fit")

    ax.set_xlabel("Redshift z")
    if z.min() < 0:
        ax.set_xlim(0, z.max())
    else:
        ax.set_xlim(z.min() - 0.05, z.max() + 0.05)
    ax.set_ylabel("Galaxy Counts")
    ax.legend(fontsize=9, loc='upper left')
    plt.tight_layout()

    n_inset = min(n_inset_max, len(valid_gaussians))
    top_n = sorted(inset_info, key=lambda x: -x['N_local'])[:n_inset]
    top_n_sorted = sorted(top_n, key=lambda x: x['mean'])
    inset_indices = [item['idx'] for item in top_n_sorted]

    inset_width = 0.3
    inset_height = 0.20
    inset_positions = {
        1: [(0.65, 0.42)],
        2: [(0.65, 0.72), (0.65, 0.42)],
        3: [(0.08, 0.42), (0.65, 0.72), (0.65, 0.42)],
        4: [(0.08, 0.42), (0.65, 0.72), (0.65, 0.42), (0.65, 0.12)],
    }
    positions = inset_positions.get(n_inset, [])

    for inset_rank, i in enumerate(inset_indices):
        z_low_fit, z_high_fit, mean, std, weight = valid_gaussians[i]
        if z_low_fit < 0:
            z_low_fit = 0
        sub_mask = (z > z_low_fit) & (z < z_high_fit)
        z_sub = z[sub_mask]
        if len(z_sub) == 0 or inset_rank >= len(positions):
            continue
        x0, y0 = positions[inset_rank]
        color = gaussian_colors[i]
        axins = fig.add_axes([x0, y0, inset_width, inset_height])
        axins.hist(z_sub, bins=15, color=color, edgecolor='black')
        axins.set_title(f"SC {i+1}", fontsize=9)
        axins.set_xlabel("z", fontsize=8)
        axins.set_ylabel("N", fontsize=8)
        axins.tick_params(labelsize=7)
        axins.set_xlim(z_low_fit, z_high_fit)

        inset_xlim = axins.get_xlim()
        inset_ylim = axins.get_ylim()
        main_ylim = ax.get_ylim()
        con1 = ConnectionPatch((z_low_fit, main_ylim[0]), (inset_xlim[0], inset_ylim[0]),
                               coordsA=ax.transData, coordsB=axins.transData,
                               color=color, linewidth=0.5, zorder=0)
        con2 = ConnectionPatch((z_high_fit, main_ylim[0]), (inset_xlim[1], inset_ylim[0]),
                               coordsA=ax.transData, coordsB=axins.transData,
                               color=color, linewidth=0.5, zorder=0)
        ax.add_artist(con1)
        ax.add_artist(con2)

    if len(valid_gaussians) > n_inset_max:
        print(f"Warning: More than {n_inset_max} subclusters; only plotting first {n_inset_max} insets.")

    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots, filename="gmm_histogram.pdf")
    return gaussian_colors


def plot_stacked_velocity_histograms(vel_data, bins=25, color=None, combined_color='orange', with_all=False, save_path=None, save_plots=True, show_plots=True):
    """Plot stacked histograms of velocity data for each subcluster.

    Parameters
    ----------
    vel_data : list of (velocities, z_mean, sigma_v) tuples
        Per-subcluster velocity data.
    bins : int
        Number of histogram bins per subcluster.
    color : list or None
        Colors for subcluster histograms. Uses color cycle if None.
    combined_color : str
        Color for the combined histogram panel.
    with_all : bool
        If True, add a combined histogram as the last panel.
    save_path : str or None
        File path to save the figure.
    save_plots, show_plots : bool
        Plot display/save controls.
    """
    # Filter to subclusters that actually have velocity data
    nonempty = [(i, v) for i, v in enumerate(vel_data) if len(v[0]) > 0]
    if not nonempty:
        print("No velocity data to plot — skipping velocity histograms.")
        return

    n_panels = len(nonempty) + (1 if with_all else 0)
    fig, axes = plt.subplots(n_panels, 1, figsize=(7, 2.5 * n_panels), sharex=False)
    if n_panels == 1:
        axes = [axes]
    fig.subplots_adjust(hspace=0.25)

    if color is None:
        default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        subcluster_colors = [default_colors[i % len(default_colors)] for i in range(len(vel_data))]
    elif len(color) == 1:
        subcluster_colors = [color] * len(vel_data)
    else:
        subcluster_colors = color

    textbox_props = dict(boxstyle="round,pad=0.35", fc="lightgrey", ec="0.5", alpha=0.5, linewidth=1)

    for panel_idx, (orig_idx, (velocities, z_mean, sigma_v)) in enumerate(nonempty):
        ax = axes[panel_idx]
        vmin, vmax = np.min(velocities), np.max(velocities)
        bins_local = np.linspace(vmin, vmax, bins)
        ax.hist(velocities, bins=bins_local, color=subcluster_colors[orig_idx], edgecolor='black', density=False)
        ax.set_title(f"SC {orig_idx+1}", loc='left', fontsize=11)
        ax.set_xlim(vmin, vmax)
        ax.axvline(0, color='gray', linestyle=':', linewidth=1, zorder=1)
        textstr = f"$\\bar{{z}}$ = {z_mean:.4f}\n$\\sigma_v$ = {sigma_v:.0f} km/s"
        ax.text(0.98, 0.96, textstr, transform=ax.transAxes, ha='right', va='top',
                fontsize=10, bbox=textbox_props)

    if with_all:
        all_velocities = np.concatenate([v[1][0] for v in nonempty])
        ax_comb = axes[-1]
        vmin, vmax = np.min(all_velocities), np.max(all_velocities)
        bins_all = np.linspace(vmin, vmax, bins)
        ax_comb.hist(all_velocities, bins=bins_all, color=combined_color, edgecolor='black', density=False)
        ax_comb.set_xlabel("Velocity (km/s)")
        ax_comb.set_title("All", loc='left', fontsize=11)
        ax_comb.axvline(0, color='gray', linestyle=':', linewidth=1, zorder=1)

    fig.supylabel("Galaxy Counts", fontsize=16)
    fig.suptitle("Subcluster Velocity Distributions", fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    finalize_figure(fig, save_path=save_path, save_plots=save_plots, show_plots=show_plots, filename="velocity_histograms.pdf")
