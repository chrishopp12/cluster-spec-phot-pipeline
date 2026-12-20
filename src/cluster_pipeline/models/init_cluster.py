"""
init_cluster.py

Cluster Initialization: Discover and Populate Metadata
---------------------------------------------------------

Handles the messy work of finding cluster data from multiple sources
(config.yaml, clusters.csv, NED/SIMBAD) so the Cluster class itself can
stay clean.

Usage:
    cluster = cluster_init("RMJ 1327")
    cluster = cluster_init("RMJ 1327", base_path="/path/to/data")
    cluster = cluster_init("RMJ 1327", ra=201.85, dec=53.78)  # override
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

from cluster_pipeline.models.cluster import Cluster, DEFAULT_BASE_PATH
from cluster_pipeline.config import load_config
from cluster_pipeline.constants import (
    DEFAULT_FOV_ARCMIN,
    DEFAULT_FOV_FULL_ARCMIN,
    DEFAULT_RA_OFFSET_ARCMIN,
    DEFAULT_DEC_OFFSET_ARCMIN,
    DEFAULT_SEARCH_RADIUS_ARCMIN,
    DEFAULT_SURVEY,
    DEFAULT_COLOR_TYPE,
    DEFAULT_PHOT_LEVELS,
    DEFAULT_PHOT_SKIP,
    DEFAULT_CONTOUR_LEVELS,
    DEFAULT_PSF_ARCSEC,
    DEFAULT_BANDWIDTH,
    DEFAULT_MAG_MIN,
    DEFAULT_LEGEND_LOC,
)


MASTER_CSV_NAME = "clusters.csv"


def cluster_init(
    identifier: str,
    *,
    base_path: Path | str | None = None,
    verbose: bool = True,
    **overrides: Any,
) -> Cluster:
    """Create a fully populated Cluster from available sources.

    Resolution order (first non-missing value wins):
        1. Explicit overrides (keyword arguments)
        2. config.yaml (per-cluster YAML in the cluster directory)
        3. clusters.csv (lightweight index at base_path)
        4. External queries (NED/SIMBAD for coords/redshift)
        5. Package defaults (for analysis parameters only)

    Parameters
    ----------
    identifier : str
        Cluster name or identifier.
    base_path : Path or str, optional
        Base directory for cluster data. Defaults to the package base path
        (override with the CLUSTER_BASE_PATH env var or --base-path).
    verbose : bool
        Print progress messages.
    **overrides
        Any Cluster field to override (ra, dec, redshift, fov, etc.).

    Returns
    -------
    Cluster
        Fully populated cluster object.
    """
    bp = Path(base_path) if base_path else DEFAULT_BASE_PATH

    # Start with a bare cluster (just identifier + base_path)
    cluster = Cluster(identifier=identifier, base_path=bp)

    # Collect values from each source (later sources don't overwrite earlier ones)
    values: dict[str, Any] = {}

    # --- Source 1: Explicit overrides (highest priority) ---
    for key, val in overrides.items():
        if val is not None:
            values[key] = val

    # --- Source 2: config.yaml ---
    cfg = load_config(cluster.cluster_path)
    if cfg:
        if verbose:
            print(f"  [config.yaml] loaded from {cluster.config_path}")
        _merge_source(values, cfg, verbose=verbose, label="config.yaml")

    # --- Source 3: clusters.csv ---
    csv_path = bp / MASTER_CSV_NAME
    if csv_path.exists():
        csv_values = _read_cluster_csv(csv_path, identifier)
        if csv_values:
            _merge_source(values, csv_values, verbose=verbose, label="clusters.csv")

    # --- Source 4: External queries (only for missing identity fields) ---
    if "name" not in values:
        values["name"] = identifier  # Use identifier as name if nothing better

    if "ra" not in values or "dec" not in values:
        try:
            from cluster_pipeline.utils.resolvers import get_coordinates
            coords = get_coordinates(identifier, verbose=verbose)
            if "ra" not in values:
                values["ra"] = float(coords.ra.deg)
            if "dec" not in values:
                values["dec"] = float(coords.dec.deg)
            if verbose:
                print(f"  [query] coords: {values.get('ra')}, {values.get('dec')}")
        except Exception as e:
            if verbose:
                print(f"  [query] coords lookup failed ({type(e).__name__}): {e}")

    if "redshift" not in values:
        try:
            from cluster_pipeline.utils.resolvers import get_redshift
            values["redshift"] = float(get_redshift(identifier, verbose=verbose))
            if verbose:
                print(f"  [query] redshift: {values['redshift']}")
        except Exception as e:
            if verbose:
                print(f"  [query] redshift lookup failed ({type(e).__name__}): {e}")

    # --- Source 5: Defaults (analysis parameters only) ---
    _apply_defaults(values)

    # --- Apply all collected values to the cluster ---
    _apply_values(cluster, values)

    if verbose:
        print(f"  Cluster initialized: {cluster.identifier} (z={cluster.redshift})")

    return cluster


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _merge_source(
    values: dict[str, Any],
    source: dict[str, Any],
    *,
    verbose: bool = False,
    label: str = "",
) -> None:
    """Merge values from a source dict, only filling keys not already set."""
    # Handle nested 'analysis' section from config.yaml
    if "analysis" in source and isinstance(source["analysis"], dict):
        for key, val in source["analysis"].items():
            if key not in values and val is not None:
                values[key] = val
                if verbose:
                    print(f"  [{label}] {key}: {val}")
        source = {k: v for k, v in source.items() if k != "analysis"}

    # Handle nested 'xray' section
    if "xray" in source and isinstance(source["xray"], dict):
        xray = source["xray"]
        if "psf" in xray and "psf" not in values:
            values["psf"] = xray["psf"]
        if "contour_levels" in xray and "contour_levels" not in values:
            values["contour_levels"] = tuple(xray["contour_levels"])
        # Remaining keys flatten onto xray_* Cluster fields
        for key in ("filename", "archival", "archival_priority",
                    "archival_radius", "archival_smooth", "archival_band", "archival_obsid",
                    "mask_sources", "mask_center_guard", "mask_regions"):
            cfg_key = f"xray_{key}"
            if key in xray and cfg_key not in values and xray[key] is not None:
                values[cfg_key] = xray[key]
        source = {k: v for k, v in source.items() if k != "xray"}

    # Handle nested 'radio' section (flattened onto radio_* Cluster fields)
    if "radio" in source and isinstance(source["radio"], dict):
        radio = source["radio"]
        for key in ("filename", "fov", "start_sigma", "n_levels", "contour_step",
                    "smooth_pix", "color", "linewidth", "mask_compact", "mask_catalog"):
            cfg_key = f"radio_{key}"
            if key in radio and cfg_key not in values and radio[key] is not None:
                values[cfg_key] = radio[key]
        source = {k: v for k, v in source.items() if k != "radio"}

    for key, val in source.items():
        if key in ("bcgs", "subclusters", "groups"):
            continue  # These are handled separately, not Cluster fields
        if key not in values and val is not None and not _is_missing(val):
            values[key] = val
            if verbose:
                print(f"  [{label}] {key}: {val}")


def _read_cluster_csv(csv_path: Path, identifier: str) -> dict[str, Any]:
    """Read a single cluster's row from clusters.csv."""
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return {}

    if "identifier" not in df.columns:
        return {}

    row = df.loc[df["identifier"].astype(str).str.strip() == str(identifier).strip()]
    if row.empty:
        return {}

    return {k: v for k, v in row.iloc[0].to_dict().items() if k != "identifier"}


def _apply_defaults(values: dict[str, Any]) -> None:
    """Fill in package defaults for analysis parameters (not identity fields)."""
    defaults = {
        "fov": DEFAULT_FOV_ARCMIN,
        "fov_full": DEFAULT_FOV_FULL_ARCMIN,
        "ra_offset": DEFAULT_RA_OFFSET_ARCMIN,
        "dec_offset": DEFAULT_DEC_OFFSET_ARCMIN,
        "search_radius": DEFAULT_SEARCH_RADIUS_ARCMIN,
        "survey": DEFAULT_SURVEY,
        "color_type": DEFAULT_COLOR_TYPE,
        "legend_loc": DEFAULT_LEGEND_LOC,
        "phot_levels": DEFAULT_PHOT_LEVELS,
        "phot_skip": DEFAULT_PHOT_SKIP,
        "contour_levels": DEFAULT_CONTOUR_LEVELS,
        "psf": DEFAULT_PSF_ARCSEC,
        "bandwidth": DEFAULT_BANDWIDTH,
        "mag_min": DEFAULT_MAG_MIN,
    }
    for key, default in defaults.items():
        if key not in values:
            values[key] = default


def _apply_values(cluster: Cluster, values: dict[str, Any]) -> None:
    """Set values on the Cluster object with type coercion."""
    # Float fields
    for key in ("ra", "dec", "ra_offset", "dec_offset", "search_radius",
                "redshift", "redshift_err",
                "z_min", "z_max", "richness", "richness_err", "fov", "fov_full",
                "psf", "bandwidth", "mag_min", "mag_max"):
        if key in values:
            setattr(cluster, key, _safe_float(values[key]))

    # Bool fields
    for key in ("exclude_point_sources", "robust_sigma"):
        if key in values:
            setattr(cluster, key, bool(values[key]))

    # Int fields
    for key in ("phot_levels", "phot_skip"):
        if key in values:
            setattr(cluster, key, _safe_int(values[key]))

    # String fields
    for key in ("name", "survey", "color_type", "legend_loc"):
        if key in values and values[key] is not None:
            setattr(cluster, key, str(values[key]))

    # Tuple fields
    if "contour_levels" in values:
        cl = values["contour_levels"]
        if isinstance(cl, (list, tuple)) and len(cl) == 3:
            cluster.contour_levels = (float(cl[0]), float(cl[1]), float(cl[2]))
        elif isinstance(cl, str):
            parts = cl.replace("(", "").replace(")", "").split(",")
            if len(parts) == 3:
                cluster.contour_levels = (float(parts[0]), float(parts[1]), float(parts[2]))

    # Spectroscopy sources (None keeps the stage default; [] disables archival queries)
    if "spec_sources" in values and values["spec_sources"] is not None:
        sources = values["spec_sources"]
        if isinstance(sources, str):
            sources = [src.strip() for src in sources.split(",") if src.strip()]
        cluster.spec_sources = tuple(str(src).lower() for src in sources)

    # X-ray fields (defaults live on the dataclass; only set what config/CLI supplied)
    if "xray_filename" in values and values["xray_filename"] is not None:
        cluster.xray_filename = str(values["xray_filename"])
    if "xray_archival" in values:
        cluster.xray_archival = bool(values["xray_archival"])
    if "xray_archival_priority" in values:
        priority = values["xray_archival_priority"]
        if isinstance(priority, str):
            priority = [p.strip() for p in priority.split(",") if p.strip()]
        cluster.xray_archival_priority = tuple(str(p).lower() for p in priority)
    for key in ("xray_archival_radius", "xray_archival_smooth"):
        if key in values:
            setattr(cluster, key, _safe_float(values[key]))
    if "xray_archival_band" in values:
        cluster.xray_archival_band = str(values["xray_archival_band"]).strip().lower()
    if values.get("xray_archival_obsid") is not None:
        cluster.xray_archival_obsid = str(values["xray_archival_obsid"])
    if "xray_mask_sources" in values:
        cluster.xray_mask_sources = bool(values["xray_mask_sources"])
    if "xray_mask_center_guard" in values:
        cluster.xray_mask_center_guard = _safe_float(values["xray_mask_center_guard"])
    if "xray_mask_regions" in values and values["xray_mask_regions"] is not None:
        cluster.xray_mask_regions = tuple(
            tuple(float(v) for v in region)
            for region in values["xray_mask_regions"]
            if isinstance(region, (list, tuple)) and len(region) == 3
        )

    # Radio fields (defaults live on the dataclass; only set what config/CLI supplied)
    for key in ("radio_fov", "radio_start_sigma", "radio_contour_step",
                "radio_smooth_pix", "radio_linewidth"):
        if key in values:
            setattr(cluster, key, _safe_float(values[key]))
    if "radio_n_levels" in values:
        cluster.radio_n_levels = _safe_int(values["radio_n_levels"])
    for key in ("radio_filename", "radio_color", "radio_mask_catalog"):
        if key in values and values[key] is not None:
            setattr(cluster, key, str(values[key]))
    if "radio_mask_compact" in values:
        cluster.radio_mask_compact = bool(values["radio_mask_compact"])


def _is_missing(val: Any) -> bool:
    """Check if a value is None, empty string, or NaN."""
    if val is None:
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    try:
        if isinstance(val, float) and np.isnan(val):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _safe_float(val: Any) -> float | None:
    if _is_missing(val):
        return None
    try:
        v = float(val)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    if _is_missing(val):
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None
