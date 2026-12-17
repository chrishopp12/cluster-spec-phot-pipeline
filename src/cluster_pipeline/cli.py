#!/usr/bin/env python3
"""
cli.py

Unified CLI for Cluster Pipeline
---------------------------------------------------------

Entry point for all pipeline operations. Installed as ``cluster-pipeline``
via pyproject.toml.

Commands:
  run   — Run pipeline stages for a cluster
  init  — Initialize a new cluster directory and config
  info  — Display cluster summary
  list  — List all known clusters from clusters.csv
"""

from __future__ import annotations

import os

import click
import pandas as pd

from cluster_pipeline.plotting.common import setup_plot_style
from cluster_pipeline.constants import PIPELINE_STAGES


# ====================================================================
# Multi-value option parsing
# ====================================================================

def _split_commas(value) -> list[str]:
    """Flatten a click ``multiple=True`` value, splitting each item on commas.

    Accepts repeated flags (``--stages spec --stages phot``), a single
    comma-separated value (``--stages spec,phot``), or any mix of the two.
    """
    tokens: list[str] = []
    for item in value:
        tokens.extend(piece.strip() for piece in str(item).split(",") if piece.strip())
    return tokens


def _stages_callback(ctx, param, value) -> tuple[str, ...]:
    """Validate --stages tokens against PIPELINE_STAGES (case-insensitive)."""
    stages = [s.lower() for s in _split_commas(value)]
    invalid = [s for s in stages if s not in PIPELINE_STAGES]
    if invalid:
        raise click.BadParameter(
            f"invalid stage(s): {', '.join(invalid)}. "
            f"Choose from: {', '.join(PIPELINE_STAGES)}."
        )
    return tuple(stages)


def _subclusters_callback(ctx, param, value) -> tuple[int, ...]:
    """Parse --subclusters tokens into integer BCG IDs."""
    ids: list[int] = []
    for tok in _split_commas(value):
        try:
            ids.append(int(tok))
        except ValueError:
            raise click.BadParameter(f"subcluster IDs must be integers, got: {tok!r}")
    return tuple(ids)


@click.group()
@click.version_option(package_name="cluster-pipeline")
def main():
    """Cluster Pipeline — uniform first-look analysis for galaxy cluster merger candidates."""
    pass


# ====================================================================
# run
# ====================================================================

@main.command()
@click.argument("cluster_id")
@click.option("--base-path", type=click.Path(exists=True, file_okay=False),
              default=None, help="Base directory for cluster data.")
@click.option("--stages", multiple=True, callback=_stages_callback, metavar="STAGE",
              help="Stages to run, comma-separated or via repeated flags "
                   "(default: all). Choices: " + ", ".join(PIPELINE_STAGES) + ".")
@click.option("--save", is_flag=True, help="Persist CLI overrides back to config.yaml.")
@click.option("--save-plots/--no-save-plots", default=True, help="Save generated figures (default: on).")
@click.option("--show-plots/--no-show-plots", default=False, help="Display figures interactively (default: off).")
@click.option("--verbose/--no-verbose", default=True, help="Print detailed progress messages (default: on).")
@click.option("--diagnostics/--no-diagnostics", default=True, help="Generate diagnostic plots (default: on).")
# Cluster overrides
@click.option("--ra", type=float, default=None, help="Override RA (degrees).")
@click.option("--dec", type=float, default=None, help="Override Dec (degrees).")
@click.option("--redshift", type=float, default=None, help="Override redshift.")
@click.option("--z-min", type=float, default=None, help="Minimum redshift for analysis.")
@click.option("--z-max", type=float, default=None, help="Maximum redshift for analysis.")
@click.option("--fov", type=float, default=None, help="Cluster FOV for subcluster-scale images (arcmin).")
@click.option("--fov-full", type=float, default=None, help="Wide-field FOV for full-cluster images (arcmin).")
@click.option("--ra-offset", type=float, default=None, help="RA offset for image centering (arcmin).")
@click.option("--dec-offset", type=float, default=None, help="Dec offset for image centering (arcmin).")
@click.option("--search-radius", type=float, default=None, help="Search radius for catalog queries (arcmin).")
@click.option("--psf", type=float, default=None, help="PSF smoothing (arcsec).")
@click.option("--survey", type=click.Choice(["legacy", "panstarrs"]), default=None)
@click.option("--legend-loc", type=str, default=None,
              help="Legend corner for field figures (e.g. 'upper right', 'lower left'); "
                   "shared across optical/X-ray/radio. Persist per-cluster with --save.")
# Xray / subcluster options
@click.option("--subclusters", multiple=True, callback=_subclusters_callback, metavar="ID",
              help="BCG indices for subclusters (e.g., --subclusters 2,6 or "
                   "--subclusters 2 --subclusters 6).")
@click.option("--radius", type=float, default=None, help="Subcluster search radius (arcmin).")
@click.option("--xray-file", type=str, default=None,
              help="X-ray FITS path relative to Xray/ (sets xray.filename).")
@click.option("--xray-archival/--no-xray-archival", "xray_archival", default=None,
              help="Fetch an archival Chandra/XMM quick-look image when no "
                   "X-ray file exists (default: on).")
# Radio options
@click.option("--radio-file", type=str, default=None,
              help="Radio FITS path relative to Radio/ (sets radio.filename).")
@click.option("--radio-fov", type=float, default=None,
              help="Radio overlay zoom FOV (arcmin); default: cluster FOV.")
@click.option("--radio-start-sigma", type=float, default=None,
              help="Lowest radio contour in units of sigma (default: 4.0).")
@click.option("--radio-n-levels", type=int, default=None,
              help="Number of radio contour levels (default: 12).")
@click.option("--radio-contour-step", type=float, default=None,
              help="Geometric step between radio contour levels (default: sqrt 2).")
def run(cluster_id, base_path, stages, save, save_plots, show_plots,
        verbose, diagnostics,
        ra, dec, redshift, z_min, z_max, fov, fov_full, ra_offset, dec_offset,
        search_radius, psf, survey, legend_loc, subclusters, radius,
        xray_file, xray_archival,
        radio_file, radio_fov, radio_start_sigma, radio_n_levels, radio_contour_step):
    """Run pipeline stages for a cluster."""
    from cluster_pipeline.models.init_cluster import cluster_init
    from cluster_pipeline.config import load_config, save_config, merge_config

    setup_plot_style()

    # --- Build CLI overrides ---
    cli_overrides = {}
    for key, val in [("ra", ra), ("dec", dec), ("redshift", redshift),
                     ("z_min", z_min), ("z_max", z_max), ("fov", fov),
                     ("fov_full", fov_full), ("ra_offset", ra_offset),
                     ("dec_offset", dec_offset), ("search_radius", search_radius),
                     ("psf", psf), ("survey", survey), ("legend_loc", legend_loc),
                     ("radius", radius)]:
        if val is not None:
            cli_overrides[key] = val

    # Xray/radio overrides are nested under 'xray'/'radio' in config but flat
    # (xray_*/radio_*) on the Cluster, so keep them separate from the
    # top-level cli_overrides.
    xray_cli = {}
    for cfg_key, val in [("filename", xray_file), ("archival", xray_archival)]:
        if val is not None:
            xray_cli[cfg_key] = val
    xray_init_overrides = {f"xray_{k}": v for k, v in xray_cli.items()}

    radio_cli = {}
    for cfg_key, val in [("filename", radio_file), ("fov", radio_fov),
                         ("start_sigma", radio_start_sigma),
                         ("n_levels", radio_n_levels),
                         ("contour_step", radio_contour_step)]:
        if val is not None:
            radio_cli[cfg_key] = val
    radio_init_overrides = {f"radio_{k}": v for k, v in radio_cli.items()}

    # --- Initialize cluster ---
    cluster = cluster_init(cluster_id, base_path=base_path, verbose=verbose,
                           **cli_overrides, **xray_init_overrides, **radio_init_overrides)

    # --- Load and merge config (auto-init if no config.yaml exists) ---
    cfg = load_config(cluster.cluster_path)
    if not cfg:
        from cluster_pipeline.config import get_default_config
        click.echo(f"No config.yaml found — initializing {cluster.identifier}")
        cluster.ensure_directories()
        cfg = get_default_config()
        cfg["identifier"] = cluster.identifier
        if cluster.name:
            cfg["name"] = cluster.name
        if cluster.ra is not None:
            cfg["ra"] = cluster.ra
        if cluster.dec is not None:
            cfg["dec"] = cluster.dec
        if cluster.redshift is not None:
            cfg["redshift"] = cluster.redshift
        if cluster.z_min is not None:
            cfg["z_min"] = cluster.z_min
        if cluster.z_max is not None:
            cfg["z_max"] = cluster.z_max
        save_config(cluster.cluster_path, cfg)
    if cli_overrides:
        cfg = merge_config(cfg, cli_overrides)
    if xray_cli:
        cfg = merge_config(cfg, {"xray": xray_cli})
    if radio_cli:
        cfg = merge_config(cfg, {"radio": radio_cli})

    # --- Resolve z_range ---
    z_lo, z_hi = cluster.resolve_z_range(z_min=z_min, z_max=z_max)

    # --- Determine stages ---
    if not stages:
        stages = PIPELINE_STAGES

    click.echo(f"\n{'='*50}")
    click.echo(f"  Cluster: {cluster.identifier}")
    click.echo(f"     Name: {cluster.name}")
    click.echo(f" Redshift: {cluster.redshift}")
    click.echo(f"  z range: [{z_lo:.4f}, {z_hi:.4f}]")
    click.echo(f"   Stages: {', '.join(stages)}")
    click.echo(f"{'='*50}\n")

    # --- Resolve the X-ray image up front (official file, else cached or
    # freshly fetched archival) so every stage that overlays X-ray contours
    # sees it — including subcluster figures, which run before Stage 8.
    # Only an xray-stage run may trigger a network fetch.
    if any(s in stages for s in ("subclusters", "xray", "radio")):
        from cluster_pipeline.xray.archives import resolve_xray_file
        resolve_xray_file(cluster, fetch=("xray" in stages), verbose=verbose)

    # --- Stage 1: Spectroscopy ---
    archival_df = None
    deimos_df = None
    manual_df = None
    if "spec" in stages:
        from cluster_pipeline.catalog.spectroscopy import run_spectroscopy
        click.echo("--- Stage 1: Spectroscopy ---")
        archival_df, deimos_df, manual_df = run_spectroscopy(
            cluster, radius_arcmin=cluster.search_radius,
            sources=None if cluster.spec_sources is None else list(cluster.spec_sources))

    # --- Stage 2: Photometry ---
    phot_dfs = None
    if "phot" in stages:
        from cluster_pipeline.catalog.photometry import run_photometry
        click.echo("\n--- Stage 2: Photometry ---")
        phot_dfs = run_photometry(cluster, surveys=["legacy", "panstarrs"],
                                  radius_arcmin=cluster.search_radius,
                                  exclude_point_sources=cluster.exclude_point_sources)

    # --- Stage 3: Matching ---
    bcgs = None
    if "matching" in stages:
        from cluster_pipeline.catalog.matching import run_matching
        click.echo("\n--- Stage 3: Catalog Matching ---")
        combined_df, matched_dfs, bcgs = run_matching(
            cluster,
            archival_df=archival_df,
            deimos_df=deimos_df,
            manual_df=manual_df,
            phot_dfs=phot_dfs,
            verbose=verbose,
        )

        # Supplement BCGs with manual entries from config.yaml
        if "bcgs" in cfg:
            from cluster_pipeline.models.bcg import BCG
            existing_ids = {b.bcg_id for b in bcgs}
            for bid, bcfg in cfg["bcgs"].items():
                bid = int(bid)
                if bid not in existing_ids:
                    manual_bcg = BCG.from_config(bid, bcfg)
                    bcgs.append(manual_bcg)
                    click.echo(f"  Added manual BCG {bid} ('{manual_bcg.label}') from config.yaml")

            # Rewrite BCGs.csv with the complete list
            _write_bcgs_csv(cluster, bcgs)

        # --- LaTeX tables ---
        from cluster_pipeline.io.tables import (
            export_redshift_table, export_new_redshift_table,
            export_bcg_table, export_cluster_summary_row,
        )

        click.echo("\n--- Tables ---")
        cluster.ensure_directories()

        try:
            export_redshift_table(cluster, combined_df)
            click.echo("    Redshift table: OK")
        except Exception as e:
            click.echo(f"    Redshift table FAILED: {e}")

        # New redshifts table (DEIMOS + manual sources)
        import glob as _glob
        new_spec_dfs = []
        deimos_path = os.path.join(cluster.redshift_path, "deimos.csv")
        if os.path.isfile(deimos_path):
            new_spec_dfs.append(pd.read_csv(deimos_path))
        for f in sorted(_glob.glob(os.path.join(cluster.redshift_path, "manual_*.csv"))):
            new_spec_dfs.append(pd.read_csv(f))
        if new_spec_dfs:
            try:
                new_spec_df = pd.concat(new_spec_dfs, ignore_index=True)
                export_new_redshift_table(cluster, new_spec_df)
                click.echo("    New redshift table: OK")
            except Exception as e:
                click.echo(f"    New redshift table FAILED: {e}")

        try:
            bcg_df = pd.read_csv(cluster.bcg_file)
            export_bcg_table(cluster, bcg_df)
            click.echo("    BCG table: OK")
        except Exception as e:
            click.echo(f"    BCG table FAILED: {e}")

        try:
            export_cluster_summary_row(cluster)
            click.echo("    Cluster summary: OK")
        except Exception as e:
            click.echo(f"    Cluster summary FAILED: {e}")

    # --- Stage 4: Red Sequence ---
    if "redseq" in stages:
        from cluster_pipeline.catalog.redsequence import run_redsequence
        click.echo("\n--- Stage 4: Red Sequence ---")
        run_redsequence(cluster)

        # CMD diagnostic plots (after red sequence fitting)
        if diagnostics:
            from cluster_pipeline.plotting.cmd import run_cluster_plots, plot_all_color_magnitude

            click.echo("\n--- CMD Plots ---")
            # 2x3 CMD overview (both surveys)
            try:
                legacy_phot = os.path.join(cluster.photometry_path, "photometry_legacy.csv")
                panstarrs_phot = os.path.join(cluster.photometry_path, "photometry_panstarrs.csv")
                legacy_matched = os.path.join(cluster.photometry_path, "legacy_matched.csv")
                panstarrs_matched = os.path.join(cluster.photometry_path, "panstarrs_matched.csv")
                leg_df = pd.read_csv(legacy_phot) if os.path.isfile(legacy_phot) else pd.DataFrame()
                pan_df = pd.read_csv(panstarrs_phot) if os.path.isfile(panstarrs_phot) else pd.DataFrame()
                leg_spec = pd.read_csv(legacy_matched) if os.path.isfile(legacy_matched) else None
                pan_spec = pd.read_csv(panstarrs_matched) if os.path.isfile(panstarrs_matched) else None

                if not leg_df.empty or not pan_df.empty:
                    plot_all_color_magnitude(
                        cluster=cluster,
                        panstarrs_df=pan_df if not pan_df.empty else pd.DataFrame(columns=leg_df.columns),
                        legacy_df=leg_df if not leg_df.empty else pd.DataFrame(columns=pan_df.columns),
                        panstarrs_spec=pan_spec,
                        legacy_spec=leg_spec,
                        show_plots=show_plots,
                        save_plots=save_plots,
                        save_path=os.path.join(cluster.photometry_path, "Images", "CMDs.pdf"),
                    )
                    click.echo("    CMD overview (2x3): OK")
            except Exception as e:
                click.echo(f"    CMD overview FAILED: {e}")

            # Per-survey CMD plots
            for s in ["legacy", "panstarrs"]:
                for ct in ["g-r", "r-i", "g-i"]:
                    try:
                        run_cluster_plots(
                            cluster, fov_size=cluster.fov, survey=s, color_type=ct,
                            ra_offset=cluster.ra_offset, dec_offset=cluster.dec_offset,
                            bandwidth=cluster.bandwidth,
                            save_plots=save_plots, show_plots=show_plots,
                        )
                        click.echo(f"    {s} {ct}: OK")
                    except Exception as e:
                        click.echo(f"    {s} {ct}: FAILED ({e})")

    # --- Subcluster building + assignment + stats + plots ---
    subcluster_list = None
    if "subclusters" in stages or "xray" in stages:
        from cluster_pipeline.subclusters.builder import build_subclusters
        from cluster_pipeline.pipelines.xray import run_subcluster_analysis

        click.echo("\n--- Stage 5: Subcluster Building ---")

        # Inject CLI subcluster IDs into config if provided
        if subclusters:
            sc_dict = {}
            for sid in subclusters:
                entry = {"bcg_id": sid}
                if radius is not None:
                    entry["radius_arcmin"] = radius
                sc_dict[sid] = entry
            cfg["subclusters"] = sc_dict

        subcluster_list = build_subclusters(cluster, bcgs=bcgs, config=cfg)

        # Write resolved subclusters back into cfg so --save persists them
        cfg["subclusters"] = {
            sc.bcg_id: sc.to_config() for sc in subcluster_list
        }

        click.echo("\n--- Stages 6-7: Subcluster Analysis ---")
        run_subcluster_analysis(cluster, subclusters=subcluster_list,
                                save_plots=save_plots, show_plots=show_plots,
                                verbose=verbose)

    # --- X-ray processing (independent of subclusters) ---
    if "xray" in stages:
        from cluster_pipeline.pipelines.xray import run_xray_imaging

        click.echo("\n--- Stage 8: X-ray Processing ---")
        run_xray_imaging(cluster, save_plots=save_plots, show_plots=show_plots,
                         verbose=verbose)

    # --- Radio overlay (independent of subclusters) ---
    if "radio" in stages:
        from cluster_pipeline.pipelines.radio import run_radio_imaging

        click.echo("\n--- Stage 10: Radio Overlay ---")
        run_radio_imaging(cluster, save_plots=save_plots, show_plots=show_plots,
                          verbose=verbose)

    # --- Persist config if --save ---
    if save:
        save_config(cluster.cluster_path, cfg)
        click.echo(f"\nConfig saved to {cluster.config_path}")

    click.echo("\nDone.")


# ====================================================================
# init
# ====================================================================

@main.command()
@click.argument("cluster_id")
@click.option("--base-path", type=click.Path(file_okay=False),
              default=None, help="Base directory for cluster data.")
@click.option("--ra", type=float, help="Right ascension (degrees).")
@click.option("--dec", type=float, help="Declination (degrees).")
@click.option("--redshift", type=float, default=None, help="Cluster redshift.")
def init(cluster_id, base_path, ra, dec, redshift):
    """Initialize a new cluster directory and config."""
    from cluster_pipeline.models.init_cluster import cluster_init
    from cluster_pipeline.config import save_config, get_default_config

    overrides = {}
    if ra is not None:
        overrides["ra"] = ra
    if dec is not None:
        overrides["dec"] = dec
    if redshift is not None:
        overrides["redshift"] = redshift

    cluster = cluster_init(cluster_id, base_path=base_path, verbose=True, **overrides)
    cluster.ensure_directories()

    # Build config from defaults + discovered values
    cfg = get_default_config()
    cfg["identifier"] = cluster.identifier
    if cluster.name:
        cfg["name"] = cluster.name
    if cluster.ra is not None:
        cfg["ra"] = cluster.ra
    if cluster.dec is not None:
        cfg["dec"] = cluster.dec
    if cluster.redshift is not None:
        cfg["redshift"] = cluster.redshift
    if cluster.z_min is not None and cluster.z_max is not None:
        cfg["z_range"] = [cluster.z_min, cluster.z_max]

    save_config(cluster.cluster_path, cfg)

    click.echo(f"\nInitialized {cluster.identifier}")
    click.echo(f"  Directory: {cluster.cluster_path}")
    click.echo(f"     Config: {cluster.config_path}")
    click.echo(cluster)


# ====================================================================
# info
# ====================================================================

@main.command()
@click.argument("cluster_id")
@click.option("--base-path", type=click.Path(exists=True, file_okay=False),
              default=None, help="Base directory for cluster data.")
def info(cluster_id, base_path):
    """Display summary information for a cluster."""
    from cluster_pipeline.models.init_cluster import cluster_init
    from cluster_pipeline.config import load_config

    cluster = cluster_init(cluster_id, base_path=base_path, verbose=False)
    click.echo(cluster)

    cfg = load_config(cluster.cluster_path)
    if cfg:
        click.echo("Config keys: " + ", ".join(cfg.keys()))
    else:
        click.echo("No config.yaml found. Run `cluster-pipeline init` to create one.")


# ====================================================================
# list
# ====================================================================

@main.command(name="list")
@click.option("--base-path", type=click.Path(exists=True, file_okay=False),
              default=None, help="Base directory for cluster data.")
def list_clusters(base_path):
    """List all known clusters from clusters.csv."""
    from cluster_pipeline.models.cluster import DEFAULT_BASE_PATH

    bp = base_path or str(DEFAULT_BASE_PATH)
    csv_path = os.path.join(bp, "clusters.csv")

    if not os.path.exists(csv_path):
        click.echo(f"No clusters.csv found at {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        click.echo("clusters.csv is empty.")
        return

    click.echo(f"{'Identifier':<25} {'Name':<35} {'z':>8}")
    click.echo("-" * 70)
    for _, row in df.iterrows():
        ident = str(row.get("identifier", ""))
        name = str(row.get("name", ""))[:33]
        z = row.get("redshift", "")
        z_str = f"{float(z):.4f}" if z and str(z).strip() else ""
        click.echo(f"{ident:<25} {name:<35} {z_str:>8}")


# ====================================================================
# Helpers
# ====================================================================

def _write_bcgs_csv(cluster, bcgs: list) -> None:
    """Write the complete BCG list to BCGs.csv.

    Includes both redMaPPer and manual BCGs. This is a data product
    with all available photometry and spectroscopy for each BCG.
    """

    rows = []
    for bcg in sorted(bcgs, key=lambda b: b.bcg_id):
        row = {
            "BCG_priority": bcg.bcg_id,
            "RA": bcg.ra,
            "Dec": bcg.dec,
            "BCG_probability": bcg.probability,
            "z": bcg.z,
            "sigma_z": bcg.sigma_z,
            "phot_z": bcg.phot_z,
            "sigma_phot_z": bcg.sigma_phot_z,
            "label": bcg.label,
        }
        # Include photometry if available (from spec+phot matching)
        for attr in ("gmag", "rmag", "imag", "phot_source",
                     "lum_weight_g", "lum_weight_r", "lum_weight_i",
                     "g_r", "r_i", "g_i"):
            row[attr] = getattr(bcg, attr, None)
        rows.append(row)

    df = pd.DataFrame(rows)
    path = cluster.bcg_file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    click.echo(f"\nWrote BCGs.csv ({len(df)} BCGs) -> {path}")
