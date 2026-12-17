#!/usr/bin/env python3
"""
archives.py

Archival X-ray Image Retrieval: Chandra & XMM Quick-Look Fallback
---------------------------------------------------------

Locates and fetches publicly archived X-ray image products when no
official (xmm_pipeline-processed) X-ray file exists for a cluster.
The fetched product is cleaned and smoothed (point-source masks,
detector footprint, exposure flat-field — see below) so it drops into
the same Stage 8 machinery as the official ``comb-adaptimsky`` image,
and is cached under ``Xray/archival/`` with a YAML manifest recording
its provenance.

Archive access (public HTTPS, no authentication):
  - Chandra: CXC footprint service cone search -> ObsIDs, then the
    broad-band (0.5-7 keV) ``full_img2`` sky image from the CDA
    ``byobsid`` tree.
  - XMM: HEASARC ``xmmmaster`` cone search -> ObsIDs, then the
    soft-band (0.5-2 keV) per-camera PPS images
    (``P{obsid}{M1,M2,PN}*IMAGE_{2,3}000.FTZ``) co-added over the
    EPIC cameras with band-matched exposure maps. Cluster emission
    concentrates in the soft band while the particle background is
    roughly flat in energy, so this carries far more contrast than
    the combined full-band ``OIMAGE8000`` (0.2-12 keV), which remains
    the ``xray.archival_band: full`` option and the automatic fallback
    when band products are absent.

Key functions:
  - resolve_xray_file()          Locate a cluster's X-ray image:
                                 official file > cached archival > fetch
                                 (re-preps from cache when mask/smoothing
                                 settings change)
  - fetch_archival_xray()        Query, download, prepare, and cache the
                                 best archival image for a position
  - find_chandra_observations()  Cone search for covering Chandra ObsIDs
  - find_xmm_observations()      Cone search for covering XMM ObsIDs
  - prepare_archival_image()     Squeeze/mask/smooth/annotate a raw product
  - load_manifest()              Read the archival cache manifest

Preparation applies the cleaning steps from ``xray/masking.py``: cataloged
point sources are circled out, the detector footprint (chip gaps, FoV
edge) is reconstructed from auxiliary products (XMM: EPIC exposure maps;
Chandra: fov1 chip polygons), and the de-sparsifying Gaussian smooth is a
normalized convolution that interpolates across the masked pixels.

Data products:
  - Xray/archival/raw/*          Raw archive downloads (image + exposure
                                 maps / source list / fov1, as served)
  - Xray/archival/{mission}_{obsid}_image.fits   Prepared drop-in image
  - Xray/archival/sources_{mission}_{obsid}.csv  Point-source cache
                                 (edit ``use`` column to veto/force masks)
  - Xray/archival/manifest.yaml  Provenance record (mission, ObsID,
                                 source URL, exposure, prep parameters)

Requirements:
  - requests, pyyaml, numpy, astropy; astroquery (XMM lookup only,
    imported lazily)

Notes:
  - Archival products are counts images, not flux-calibrated: the XMM
    exposure flat-field removes vignetting and chip-gap structure in a
    relative sense only. They are suitable for first-look morphology
    (contours, GGM) only — production analysis still goes through the
    official xmm_pipeline processing.
  - Raw archive images are Poisson-sparse (~85% zero pixels), which the
    Stage 8 hole-filling would misread as detector gaps; the preparation
    step therefore applies a modest Gaussian smoothing
    (``xray.archival_smooth`` arcsec FWHM) to put them in the same regime
    as the adaptively smoothed official product.
  - All network failures degrade gracefully: callers receive None and the
    pipeline proceeds along its existing "no X-ray data" path.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from astropy.io import fits
from astropy.io.votable import parse_single_table
from astropy.wcs import WCS
import astropy.units as u

from cluster_pipeline.constants import (
    DEFAULT_XRAY_ARCHIVAL_PRIORITY,
    DEFAULT_XRAY_ARCHIVAL_RADIUS_ARCMIN,
    DEFAULT_XRAY_ARCHIVAL_SMOOTH_ARCSEC,
    DEFAULT_XRAY_ARCHIVAL_BAND,
    DEFAULT_XRAY_EXPOSURE_FLATTEN,
    DEFAULT_XRAY_EXPOSURE_FLOOR,
    DEFAULT_XRAY_MASK_BCG_GUARD_ARCMIN,
    DEFAULT_XRAY_MASK_CENTER_GUARD_ARCMIN,
    DEFAULT_XRAY_MASK_SOURCES,
    DEFAULT_XRAY_QPB_EXCLUDE_ARCMIN,
)
from cluster_pipeline.utils.coordinates import make_skycoord, arcsec_to_pixel_std
from cluster_pipeline.xray.masking import (
    build_circle_mask,
    exposure_flat_from_expmaps,
    flatten_exposure,
    footprint_from_fov,
    load_sources_csv,
    masked_smoothing,
    point_sources_from_csc,
    point_sources_from_obsmli,
    save_sources_csv,
    select_sources,
    source_mask_radii,
)

# Archive endpoints (public, unauthenticated)
CHANDRA_FOOTPRINT_URL = "https://cxcfps.cfa.harvard.edu/cgi-bin/cda/footprint/get_vo_table.pl"
CHANDRA_ARCHIVE_URL = "https://cxc.cfa.harvard.edu/cdaftp/byobsid/{last_digit}/{obsid}/primary/"
XMM_ARCHIVE_URL = "https://heasarc.gsfc.nasa.gov/FTP/xmm/data/rev0/{obsid}/PPS/"

QUERY_TIMEOUT = 60      # seconds, observation searches and listings
DOWNLOAD_TIMEOUT = 300  # seconds, image downloads
HTTP_RETRIES = 3        # extra attempts for a failed archive request
HTTP_BACKOFF = 5        # seconds; doubles after each failed attempt
RETRY_STATUS = (404, 429)  # non-5xx statuses worth retrying

ARCHIVAL_SUBDIR = "archival"
MANIFEST_NAME = "manifest.yaml"


# ====================================================================
# Observation lookup
# ====================================================================

def _http_get(url: str, **kwargs) -> requests.Response:
    """GET with retries on connection errors and 404/429/5xx responses.

    HEASARC's load-balanced FTP mirror intermittently answers 404 for
    PPS files its own directory listing shows, so 404 is retried too.

    Parameters
    ----------
    url : str
        Request URL.
    **kwargs
        Passed to ``requests.get`` (e.g. ``timeout``, ``params``).

    Returns
    -------
    requests.Response
        The last response; callers still check its status.
    """
    wait = HTTP_BACKOFF
    for attempt in range(HTTP_RETRIES + 1):
        try:
            response = requests.get(url, **kwargs)
        except requests.RequestException:
            if attempt == HTTP_RETRIES:
                raise
        else:
            if response.status_code < 500 and response.status_code not in RETRY_STATUS:
                return response
            if attempt == HTTP_RETRIES:
                return response
        time.sleep(wait)
        wait *= 2
    return response


def _sep_arcmin(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Angular separation between two positions in arcmin."""
    c1 = make_skycoord([ra1], [dec1])
    c2 = make_skycoord([ra2], [dec2])
    return float(c1.separation(c2).to_value(u.arcmin)[0])


def _chandra_candidates_from_table(
    table,
    ra: float,
    dec: float,
    radius_arcmin: float,
) -> list[dict]:
    """Reduce a footprint-service table to ranked Chandra candidates.

    Keeps imaging ACIS observations (no gratings) whose pointing lies
    within ``radius_arcmin`` of the target, deduplicated by ObsID (the
    service returns one row per chip footprint), sorted by exposure.

    Parameters
    ----------
    table : astropy.table.Table
        Footprint-service VOTable rows (columns ObsId, target_name,
        obs_date, RA, Dec, Instrument, Exposure, Grating).
    ra, dec : float
        Target position in degrees.
    radius_arcmin : float
        Maximum pointing offset to accept.

    Returns
    -------
    list of dict
        Candidate records, best first. Keys: mission, obsid, target,
        instrument, exposure_ks, obs_date, sep_arcmin.
    """
    candidates = []
    seen = set()
    for row in table:
        try:
            obsid = str(int(row["ObsId"]))
        except (KeyError, TypeError, ValueError):
            continue
        if obsid in seen:
            continue
        seen.add(obsid)

        instrument = str(row["Instrument"]).strip().upper()
        grating = str(row["Grating"]).strip().upper()
        if not instrument.startswith("ACIS") or grating != "NONE":
            continue

        try:
            sep = _sep_arcmin(ra, dec, float(row["RA"]), float(row["Dec"]))
        except (TypeError, ValueError):
            continue
        if sep > radius_arcmin:
            continue

        try:
            exposure_ks = float(row["Exposure"])
        except (KeyError, TypeError, ValueError):
            exposure_ks = 0.0

        candidates.append({
            "mission": "chandra",
            "obsid": obsid,
            "target": str(row["target_name"]) if "target_name" in table.colnames else "",
            "instrument": instrument,
            "exposure_ks": exposure_ks,
            "obs_date": str(row["obs_date"]) if "obs_date" in table.colnames else "",
            "sep_arcmin": round(sep, 2),
        })

    candidates.sort(key=lambda c: (-c["exposure_ks"], c["sep_arcmin"]))
    return candidates


def find_chandra_observations(
    ra: float,
    dec: float,
    radius_arcmin: float = DEFAULT_XRAY_ARCHIVAL_RADIUS_ARCMIN,
    timeout: float = QUERY_TIMEOUT,
) -> list[dict]:
    """Find public Chandra imaging observations covering a position.

    Queries the CXC footprint service with a box of side
    ``2 * radius_arcmin`` and filters to gratings-free ACIS pointings
    within ``radius_arcmin`` of the target.

    Parameters
    ----------
    ra, dec : float
        Target position in degrees (ICRS).
    radius_arcmin : float
        Search radius. [default: 15.0]
    timeout : float
        HTTP timeout in seconds.

    Returns
    -------
    list of dict
        Ranked candidates (longest exposure first); may be empty.
    """
    size_deg = 2.0 * radius_arcmin / 60.0
    response = _http_get(
        CHANDRA_FOOTPRINT_URL,
        params={"pos": f"{ra},{dec}", "size": f"{size_deg:.4f}"},
        timeout=timeout,
    )
    response.raise_for_status()
    table = parse_single_table(BytesIO(response.content)).to_table()
    return _chandra_candidates_from_table(table, ra, dec, radius_arcmin)


def _xmm_candidates_from_table(table, ra: float, dec: float) -> list[dict]:
    """Reduce an ``xmmmaster`` table to ranked XMM candidates.

    Keeps observations already in the public archive, sorted by duration.

    Parameters
    ----------
    table : astropy.table.Table
        HEASARC xmmmaster rows (columns obsid, status, name, ra, dec,
        duration, ...).
    ra, dec : float
        Target position in degrees (for the separation diagnostic).

    Returns
    -------
    list of dict
        Candidate records, best first (same schema as the Chandra helper,
        with instrument "EPIC").
    """
    candidates = []
    for row in table:
        status = str(row["status"]).strip().lower() if "status" in table.colnames else ""
        if status not in ("archived", "processed"):
            continue

        obsid = str(row["obsid"]).strip().zfill(10)
        try:
            exposure_ks = float(row["duration"]) / 1000.0
        except (KeyError, TypeError, ValueError):
            exposure_ks = 0.0
        try:
            sep = _sep_arcmin(ra, dec, float(row["ra"]), float(row["dec"]))
        except (TypeError, ValueError):
            sep = np.nan

        candidates.append({
            "mission": "xmm",
            "obsid": obsid,
            "target": str(row["name"]) if "name" in table.colnames else "",
            "instrument": "EPIC",
            "exposure_ks": round(exposure_ks, 2),
            "obs_date": str(row["time"]) if "time" in table.colnames else "",
            "sep_arcmin": round(sep, 2) if np.isfinite(sep) else None,
        })

    candidates.sort(key=lambda c: -c["exposure_ks"])
    return candidates


def find_xmm_observations(
    ra: float,
    dec: float,
    radius_arcmin: float = DEFAULT_XRAY_ARCHIVAL_RADIUS_ARCMIN,
    timeout: float = QUERY_TIMEOUT,
) -> list[dict]:
    """Find public XMM observations covering a position.

    Cone-searches the HEASARC ``xmmmaster`` catalog and keeps archived
    observations, ranked by duration.

    Parameters
    ----------
    ra, dec : float
        Target position in degrees (ICRS).
    radius_arcmin : float
        Cone search radius. [default: 15.0]
    timeout : float
        Query timeout in seconds (astroquery honors its own timeout
        configuration; this is a best-effort hint).

    Returns
    -------
    list of dict
        Ranked candidates (longest duration first); may be empty.
    """
    # Lazy import: astroquery is slow to import and only needed here
    from astroquery.heasarc import Heasarc

    coord = make_skycoord([ra], [dec])[0]
    table = Heasarc.query_region(coord, catalog="xmmmaster",
                                 radius=radius_arcmin * u.arcmin)
    if table is None or len(table) == 0:
        return []
    return _xmm_candidates_from_table(table, ra, dec)


# ====================================================================
# Product download
# ====================================================================

def download_chandra_image(
    obsid: str,
    dest_dir: str | Path,
    timeout: float = DOWNLOAD_TIMEOUT,
    verbose: bool = True,
) -> tuple[Path, str] | None:
    """Download the Chandra full-field sky image for an ObsID.

    Retrieves the standard ``*_full_img2.fits.gz`` primary product from
    the CDA ``byobsid`` tree (version discovered from the directory
    listing).

    Parameters
    ----------
    obsid : str
        Chandra observation ID.
    dest_dir : str or Path
        Directory to save the raw download into.
    timeout : float
        HTTP timeout in seconds.
    verbose : bool
        Print progress messages.

    Returns
    -------
    (Path, str) or None
        Path to the downloaded file and its source URL, or None if the
        observation has no public full_img2 product.
    """
    base_url = CHANDRA_ARCHIVE_URL.format(last_digit=int(obsid) % 10, obsid=obsid)
    listing = _http_get(base_url, timeout=QUERY_TIMEOUT)
    if listing.status_code != 200:
        return None
    matches = re.findall(r'href="([^"]*full_img2\.fits(?:\.gz)?)"', listing.text)
    if not matches:
        return None

    url = base_url + matches[0]
    response = _http_get(url, timeout=timeout)
    response.raise_for_status()

    dest = Path(dest_dir) / matches[0]
    dest.write_bytes(response.content)
    if verbose:
        print(f"    Downloaded {matches[0]} ({len(response.content)/1e6:.1f} MB)")
    return dest, url


def download_xmm_image(
    obsid: str,
    dest_dir: str | Path,
    timeout: float = DOWNLOAD_TIMEOUT,
    verbose: bool = True,
) -> tuple[Path, str] | None:
    """Download the combined EPIC sky image for an XMM ObsID.

    Retrieves the full-band PPS product ``P{obsid}EPX000OIMAGE8000.FTZ``
    (EPIC combined, 0.2-12 keV) from the HEASARC XMM mirror.

    Parameters
    ----------
    obsid : str
        XMM observation ID (10 digits).
    dest_dir : str or Path
        Directory to save the raw download into.
    timeout : float
        HTTP timeout in seconds.
    verbose : bool
        Print progress messages.

    Returns
    -------
    (Path, str) or None
        Path to the downloaded file and its source URL, or None if the
        observation has no combined EPIC image product.
    """
    base_url = XMM_ARCHIVE_URL.format(obsid=obsid)
    listing = _http_get(base_url, timeout=QUERY_TIMEOUT)
    if listing.status_code != 200:
        return None
    matches = re.findall(r'href="(P[^"]*EPX000OIMAGE8[^"]*\.FTZ)"', listing.text)
    if not matches:
        return None

    url = base_url + matches[0]
    response = _http_get(url, timeout=timeout)
    response.raise_for_status()

    dest = Path(dest_dir) / matches[0]
    dest.write_bytes(response.content)
    if verbose:
        print(f"    Downloaded {matches[0]} ({len(response.content)/1e6:.2f} MB)")
    return dest, url


def _sum_band_images(paths: list[Path], out_path: Path, verbose: bool = True) -> Path | None:
    """Sum same-grid PPS band images into one EPIC counts image.

    All EPIC sky images of an observation share the same 4-arcsec sky
    pixel grid, so per-camera per-band products co-add directly. Files
    whose shape disagrees with the first are skipped with a warning.

    Returns the written path, or None when nothing usable was summed.
    """
    total, header, used = None, None, []
    for path in paths:
        try:
            with fits.open(path) as hdul:
                hdu = next((h for h in hdul if h.data is not None), None)
                if hdu is None:
                    continue
                data = np.squeeze(np.asarray(hdu.data, dtype=float))
                if total is None:
                    total = np.zeros_like(data)
                    header = hdu.header.copy()
                if data.shape != total.shape:
                    print(f"    Band image {Path(path).name} shape {data.shape} "
                          f"!= {total.shape} — skipping")
                    continue
                total += np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
                used.append(Path(path).name)
        except Exception as e:
            print(f"    Band image {Path(path).name} unreadable ({type(e).__name__}) — skipping")
    if total is None or not used:
        return None
    header.add_history(f"EPIC soft-band co-add of {len(used)} PPS band image(s):")
    for name in used:
        header.add_history(f"  {name}")
    fits.writeto(out_path, total.astype(np.float32), header, overwrite=True)
    if verbose:
        print(f"    Co-added {len(used)} band image(s) -> {out_path.name} "
              f"({total.sum():.0f} counts)")
    return out_path


def download_xmm_soft_image(
    obsid: str,
    dest_dir: str | Path,
    timeout: float = DOWNLOAD_TIMEOUT,
    verbose: bool = True,
) -> tuple[Path, str, list[Path]] | None:
    """Build the EPIC soft-band (0.5-2 keV) image for an XMM ObsID.

    The PPS carries no EPIC-combined soft image, only per-camera
    per-band products, so this downloads every
    ``P{obsid}{M1,M2,PN}*IMAGE_{2,3}000.FTZ`` (bands 2+3 = 0.5-2 keV)
    and co-adds them, along with the matching band exposure maps for
    the footprint/flat-field. Cluster emission at z ~ 0.1-0.5 lives
    almost entirely in this band while the particle background is
    roughly flat in energy, so the soft image carries ~2.5x the
    source/background contrast of the full-band OIMAGE.

    Parameters
    ----------
    obsid : str
        XMM observation ID (10 digits).
    dest_dir : str or Path
        Directory to save the raw downloads into.
    timeout : float
        HTTP timeout in seconds.
    verbose : bool
        Print progress messages.

    Returns
    -------
    (Path, str, list of Path) or None
        The co-added soft image, its source URL (the PPS directory),
        and the band-matched exposure maps; None when the observation
        has no band image products.
    """
    base_url = XMM_ARCHIVE_URL.format(obsid=obsid)
    try:
        listing = _http_get(base_url, timeout=QUERY_TIMEOUT)
    except Exception:
        return None
    if listing.status_code != 200:
        return None

    image_names = sorted(set(re.findall(
        r'href="(P[^"]*(?:M1|M2|PN)[A-Z0-9]{4}IMAGE_[23]000\.FTZ)"', listing.text)))
    if not image_names:
        return None

    images = []
    for name in image_names:
        try:
            response = _http_get(base_url + name, timeout=timeout)
            response.raise_for_status()
            dest = Path(dest_dir) / name
            dest.write_bytes(response.content)
            images.append(dest)
        except Exception as e:
            print(f"    Band image {name} failed ({type(e).__name__})")
    if len(images) < len(image_names):
        print(f"    Only {len(images)} of {len(image_names)} band images retrieved; "
              f"refusing a partial soft-band co-add")
        return None
    if verbose:
        print(f"    Downloaded {len(images)} soft-band (0.5-2 keV) image(s)")

    expmap_names = sorted(set(re.findall(
        r'href="(P[^"]*(?:M1|M2|PN)[A-Z0-9]{4}EXPMAP[23]000\.FTZ)"', listing.text)))
    expmaps = []
    for name in expmap_names:
        try:
            response = _http_get(base_url + name, timeout=timeout)
            response.raise_for_status()
            dest = Path(dest_dir) / name
            dest.write_bytes(response.content)
            expmaps.append(dest)
        except Exception as e:
            print(f"    Exposure map {name} failed ({type(e).__name__})")
    if expmaps and verbose:
        print(f"    Downloaded {len(expmaps)} band-matched exposure map(s)")

    summed = _sum_band_images(images, Path(dest_dir) / f"P{obsid}EPX000SOFT2300.fits",
                              verbose=verbose)
    if summed is None:
        return None
    return summed, base_url, expmaps


def download_xmm_aux(
    obsid: str,
    dest_dir: str | Path,
    timeout: float = DOWNLOAD_TIMEOUT,
    include_expmaps: bool = True,
    verbose: bool = True,
) -> dict:
    """Download the masking aux products for an XMM ObsID.

    Retrieves the per-instrument full-band EPIC exposure maps
    (``P{obsid}{M1,M2,PN}*EXPMAP8000.FTZ``, for the detector footprint)
    and the EPIC observation source list
    (``P{obsid}EPX000OBSMLI0000.FTZ``, for point-source masking).

    Parameters
    ----------
    obsid : str
        XMM observation ID (10 digits).
    dest_dir : str or Path
        Directory to save the raw downloads into.
    timeout : float
        HTTP timeout in seconds.
    include_expmaps : bool
        Also fetch the full-band exposure maps. Pass False when
        band-matched exposure maps were already retrieved with a
        soft-band image. [default: True]
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict
        Keys ``expmaps`` (list of Paths) and ``srclist`` (Path), present
        only for products actually retrieved. Failures leave keys absent.
    """
    aux: dict = {}
    base_url = XMM_ARCHIVE_URL.format(obsid=obsid)
    try:
        listing = _http_get(base_url, timeout=QUERY_TIMEOUT)
    except Exception:
        return aux
    if listing.status_code != 200:
        return aux

    expmap_names = sorted(set(re.findall(
        r'href="(P[^"]*(?:M1|M2|PN)[A-Z0-9]{4}EXPMAP8000\.FTZ)"', listing.text))) \
        if include_expmaps else []
    expmaps = []
    for name in expmap_names:
        try:
            response = _http_get(base_url + name, timeout=timeout)
            response.raise_for_status()
            dest = Path(dest_dir) / name
            dest.write_bytes(response.content)
            expmaps.append(dest)
        except Exception as e:
            print(f"    Exposure map {name} failed ({type(e).__name__})")
    if expmaps:
        aux["expmaps"] = expmaps
        if verbose:
            print(f"    Downloaded {len(expmaps)} EPIC exposure map(s)")

    srclist_names = re.findall(r'href="(P[^"]*EPX000OBSMLI0000\.FTZ)"', listing.text)
    if srclist_names:
        try:
            response = _http_get(base_url + srclist_names[0], timeout=timeout)
            response.raise_for_status()
            dest = Path(dest_dir) / srclist_names[0]
            dest.write_bytes(response.content)
            aux["srclist"] = dest
            if verbose:
                print(f"    Downloaded EPIC source list {srclist_names[0]}")
        except Exception as e:
            print(f"    Source list {srclist_names[0]} failed ({type(e).__name__})")

    return aux


def download_chandra_fov(
    obsid: str,
    dest_dir: str | Path,
    timeout: float = DOWNLOAD_TIMEOUT,
    verbose: bool = True,
) -> Path | None:
    """Download the fov1 chip-polygon region file for a Chandra ObsID.

    Parameters
    ----------
    obsid : str
        Chandra observation ID.
    dest_dir : str or Path
        Directory to save the raw download into.
    timeout : float
        HTTP timeout in seconds.
    verbose : bool
        Print progress messages.

    Returns
    -------
    Path or None
        Path to the downloaded fov1 file, or None if unavailable.
    """
    base_url = CHANDRA_ARCHIVE_URL.format(last_digit=int(obsid) % 10, obsid=obsid)
    try:
        listing = _http_get(base_url, timeout=QUERY_TIMEOUT)
    except Exception:
        return None
    if listing.status_code != 200:
        return None
    matches = re.findall(r'href="([^"]*_fov1\.fits(?:\.gz)?)"', listing.text)
    if not matches:
        return None
    try:
        response = _http_get(base_url + matches[0], timeout=timeout)
        response.raise_for_status()
    except Exception as e:
        print(f"    fov1 download failed ({type(e).__name__})")
        return None
    dest = Path(dest_dir) / matches[0]
    dest.write_bytes(response.content)
    if verbose:
        print(f"    Downloaded chip footprint {matches[0]}")
    return dest


# ====================================================================
# Image preparation
# ====================================================================

def prepare_archival_image(
    raw_path: str | Path,
    out_path: str | Path,
    smooth_arcsec: float = DEFAULT_XRAY_ARCHIVAL_SMOOTH_ARCSEC,
    provenance: dict | None = None,
    mask_circles: list[tuple[float, float, float]] | None = None,
    footprint_files: dict | None = None,
    flat_exclude: tuple[float, float, float] | None = None,
    verbose: bool = True,
) -> Path:
    """Prepare a raw archive image as a drop-in Stage 8 X-ray file.

    Squeezes the image to 2D, zeroes non-finite pixels, masks point
    sources and off-detector sky, and smooths with a normalized Gaussian
    convolution that interpolates across the masked pixels (so chip gaps
    and AGN holes neither drag down neighboring emission nor survive as
    fake structure). Writes a clean single-HDU FITS with provenance
    keywords.

    Parameters
    ----------
    raw_path : str or Path
        Raw archive product (plain, gzipped, or .FTZ FITS).
    out_path : str or Path
        Destination for the prepared image.
    smooth_arcsec : float
        Gaussian FWHM in arcsec; 0 disables smoothing. [default: 8.0]
    provenance : dict or None
        Optional record with keys ``mission``, ``obsid``, ``source_url``
        written into the output header.
    mask_circles : list of (ra, dec, radius_arcsec) or None
        Point-source regions to interpolate over.
    footprint_files : dict or None
        Detector-footprint inputs: ``{"expmaps": [paths]}`` (XMM) or
        ``{"fov": path}`` (Chandra). Off-footprint sky is zeroed; with
        exposure maps the counts are also flat-fielded.
    flat_exclude : (ra, dec, radius_arcmin) or None
        Region excluded from the flat-field's particle-background
        estimate (normally the cluster).
    verbose : bool
        Print progress messages.

    Returns
    -------
    Path
        The prepared image path (same as ``out_path``).

    Raises
    ------
    ValueError
        If the product has no 2D image or no celestial WCS.
    """
    with fits.open(raw_path) as hdul:
        hdu = next((h for h in hdul if h.data is not None), None)
        if hdu is None:
            raise ValueError(f"No image data in {raw_path}")
        data = np.squeeze(np.asarray(hdu.data, dtype=float))
        header = hdu.header.copy()

    if data.ndim != 2:
        raise ValueError(f"Expected a 2D image after squeeze, got {data.ndim}D ({raw_path})")
    wcs = WCS(header, naxis=2)
    if not wcs.has_celestial:
        raise ValueError(f"No celestial WCS in {raw_path}")

    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    footprint = None
    fp_kind = "none"
    flattened = False
    lowexp = None
    files = footprint_files or {}
    particles = 0.0
    if files.get("expmaps"):
        flat, footprint = exposure_flat_from_expmaps(files["expmaps"], data.shape,
                                                     verbose=verbose)
        fp_kind = "expmaps" if footprint is not None else "none"
        if flat is not None and DEFAULT_XRAY_EXPOSURE_FLATTEN:
            exclude_pix = None
            if flat_exclude is not None:
                x0, y0 = wcs.wcs_world2pix([flat_exclude[0]], [flat_exclude[1]], 0)
                pixscale = np.abs(wcs.proj_plane_pixel_scales()[0]).to_value(u.arcsec)
                exclude_pix = (float(x0[0]), float(y0[0]),
                               flat_exclude[2] * 60.0 / float(pixscale))
            data, lowexp, particles = flatten_exposure(
                data, flat, footprint, floor=DEFAULT_XRAY_EXPOSURE_FLOOR,
                exclude=exclude_pix)
            flattened = True
    elif files.get("fov"):
        footprint = footprint_from_fov(files["fov"], data.shape, wcs)
        fp_kind = "fov" if footprint is not None else "none"

    circles = [c for c in (mask_circles or [])
               if len(c) == 3 and all(np.isfinite(v) for v in c)]
    bad = lowexp
    if circles:
        ras, decs, radii = (np.array([c[i] for c in circles]) for i in range(3))
        circle_mask = build_circle_mask(data.shape, wcs, ras, decs, radii)
        bad = circle_mask if bad is None else (bad | circle_mask)

    kernel_std = (arcsec_to_pixel_std(smooth_arcsec, wcs)
                  if smooth_arcsec and smooth_arcsec > 0 else 0.0)
    data = masked_smoothing(data, kernel_std, bad=bad, footprint=footprint)

    prov = provenance or {}
    out_header = wcs.to_header()
    for key in ("TELESCOP", "INSTRUME", "OBS_ID", "OBJECT", "DATE-OBS",
                "EXPOSURE", "DURATION", "BUNIT"):
        if key in header:
            out_header[key] = header[key]
    out_header["ARCHMISS"] = (str(prov.get("mission", "")).upper(), "Archival quick-look mission")
    out_header["ARCHOBS"] = (str(prov.get("obsid", "")), "Archival observation ID")
    if prov.get("band"):
        out_header["ARCHBAND"] = (str(prov["band"]),
                                  "Energy band (soft=0.5-2, full=0.2-12, broad=0.5-7 keV)")
    out_header["ARCHSMTH"] = (float(smooth_arcsec or 0.0), "Gaussian FWHM applied (arcsec)")
    out_header["ARCHNSRC"] = (len(circles), "Point-source regions masked")
    out_header["ARCHFPT"] = (fp_kind, "Detector footprint mask (expmaps/fov/none)")
    out_header["ARCHEXPC"] = (flattened, "Relative exposure flat-field applied")
    out_header["ARCHQPB"] = (round(float(particles), 4),
                             "Particle level held out of the flat (cts/pix)")
    out_header["ARCHDATE"] = (datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                              "Archival retrieval date (UTC)")
    out_header.add_history("Archival quick-look counts image fetched by cluster_pipeline.")
    out_header.add_history("Not exposure-corrected; first-look morphology only.")
    if circles or footprint is not None:
        out_header.add_history(
            f"Masked smoothing: {len(circles)} source region(s), footprint {fp_kind}.")
    if prov.get("source_url"):
        out_header.add_history(f"Source: {prov['source_url']}")

    out_path = Path(out_path)
    fits.writeto(out_path, data.astype(np.float32), out_header, overwrite=True)
    if verbose:
        print(f"    Prepared archival image -> {out_path.name} "
              f"(smoothed {smooth_arcsec:.1f}\" FWHM, {len(circles)} source(s) masked, "
              f"footprint: {fp_kind})")
    return out_path


# ====================================================================
# Manifest
# ====================================================================

def manifest_path(xray_path: str | Path) -> str:
    """Return the archival manifest path for a cluster's Xray/ directory."""
    return os.path.join(str(xray_path), ARCHIVAL_SUBDIR, MANIFEST_NAME)


def load_manifest(xray_path: str | Path) -> dict | None:
    """Load the archival cache manifest, or None if absent/unreadable."""
    path = manifest_path(xray_path)
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            manifest = yaml.safe_load(f)
        return manifest if isinstance(manifest, dict) else None
    except Exception:
        return None


def _write_manifest(xray_path: str | Path, manifest: dict) -> None:
    """Write the archival cache manifest (creates the directory)."""
    path = manifest_path(xray_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(manifest, f, default_flow_style=False, sort_keys=False)


# ====================================================================
# Mask orchestration
# ====================================================================

def _image_center(raw_path: str | Path) -> tuple[float, float, float]:
    """Image center (RA, Dec, deg) and center-to-corner radius (arcmin).

    The center approximates the pointing (for off-axis mask radii) and
    the radius bounds a catalog cone search covering the whole image.
    """
    with fits.open(raw_path) as hdul:
        hdu = next((h for h in hdul if h.data is not None), None)
        if hdu is None:
            raise ValueError(f"No image data in {raw_path}")
        shape = np.squeeze(np.asarray(hdu.data)).shape
        wcs = WCS(hdu.header, naxis=2)
    ny, nx = shape
    ra_c, dec_c = (float(v[0]) for v in wcs.wcs_pix2world([(nx - 1) / 2], [(ny - 1) / 2], 0))
    ra_0, dec_0 = (float(v[0]) for v in wcs.wcs_pix2world([0.0], [0.0], 0))
    return ra_c, dec_c, _sep_arcmin(ra_c, dec_c, ra_0, dec_0)


def _bcg_guards(cluster) -> list[tuple[float, float, float]]:
    """Guard circles at the cluster's BCG positions.

    Cluster cores live on BCGs, and ``emldetect``/CSC fit compact cool
    cores (or BCG AGN blended with them) as point-like — A98N's and
    A913's primary X-ray peaks, for example, are cataloged as point
    sources. First-look morphology must not erase those, so BCG
    neighborhoods are never auto-masked (a CSV ``use=2`` still forces
    a specific source).
    """
    bcg_file = getattr(cluster, "bcg_file", None)
    if not bcg_file or not os.path.isfile(bcg_file):
        return []
    try:
        bcgs = pd.read_csv(bcg_file)
    except Exception:
        return []
    if not {"RA", "Dec"}.issubset(bcgs.columns):
        return []
    return [(float(row["RA"]), float(row["Dec"]), DEFAULT_XRAY_MASK_BCG_GUARD_ARCMIN)
            for _, row in bcgs.iterrows()
            if np.isfinite(row["RA"]) and np.isfinite(row["Dec"])]


def _prep_params(cluster) -> dict:
    """The config-driven prep settings, as stored under manifest ``prep``.

    ``band`` records the *requested* XMM energy band; when the archive
    lacks band products the fetch falls back to full band but still
    stores the request here, so the cache never thrashes on re-fetches.
    """
    regions = getattr(cluster, "xray_mask_regions", None) or ()
    band = str(getattr(cluster, "xray_archival_band",
                       DEFAULT_XRAY_ARCHIVAL_BAND) or "").strip().lower()
    if band not in ("soft", "full"):
        band = DEFAULT_XRAY_ARCHIVAL_BAND
    return {
        "smooth_arcsec": float(getattr(cluster, "xray_archival_smooth",
                                       DEFAULT_XRAY_ARCHIVAL_SMOOTH_ARCSEC) or 0.0),
        "mask_sources": bool(getattr(cluster, "xray_mask_sources",
                                     DEFAULT_XRAY_MASK_SOURCES)),
        "mask_center_guard": float(getattr(cluster, "xray_mask_center_guard",
                                           DEFAULT_XRAY_MASK_CENTER_GUARD_ARCMIN) or 0.0),
        "mask_regions": [[float(v) for v in reg] for reg in regions],
        "band": band,
    }


def _prep_is_current(manifest: dict, params: dict, xray_path: str | Path) -> bool:
    """Whether the cached prepared image matches the requested settings.

    Stale when any config-driven prep parameter differs from the
    manifest record (older manifests without a ``prep`` block are always
    stale) or when the source-list CSV has been edited since the
    prepared image was written.
    """
    prep = manifest.get("prep")
    if not isinstance(prep, dict):
        return False
    for key, value in params.items():
        if prep.get(key) != value:
            return False

    csv_rel = manifest.get("sources_csv")
    img_rel = manifest.get("filename")
    if csv_rel and img_rel:
        csv_path = os.path.join(str(xray_path), csv_rel)
        img_path = os.path.join(str(xray_path), img_rel)
        if (os.path.isfile(csv_path) and os.path.isfile(img_path)
                and os.path.getmtime(csv_path) > os.path.getmtime(img_path)):
            return False
    return True


def _aux_rel(aux: dict, xray_path: str | Path) -> dict:
    """Aux-product paths relative to the cluster's Xray/ directory."""
    rel = {}
    if aux.get("expmaps"):
        rel["expmaps"] = [os.path.relpath(str(p), str(xray_path)) for p in aux["expmaps"]]
    for key in ("srclist", "fov"):
        if aux.get(key):
            rel[key] = os.path.relpath(str(aux[key]), str(xray_path))
    return rel


def _ensure_aux_products(
    mission: str,
    obsid: str,
    raw_dir: str | Path,
    manifest: dict,
    xray_path: str | Path,
    verbose: bool = True,
) -> dict:
    """Resolve aux products from the cache, downloading any missing ones."""
    aux: dict = {}
    aux_rel = manifest.get("aux_files") or {}
    expmaps = [os.path.join(str(xray_path), p) for p in aux_rel.get("expmaps", [])]
    expmaps = [p for p in expmaps if os.path.isfile(p)]
    if expmaps:
        aux["expmaps"] = expmaps
    for key in ("srclist", "fov"):
        p = aux_rel.get(key)
        if p and os.path.isfile(os.path.join(str(xray_path), p)):
            aux[key] = os.path.join(str(xray_path), p)

    try:
        if mission == "xmm" and ("expmaps" not in aux or "srclist" not in aux):
            fetched = download_xmm_aux(obsid, raw_dir, verbose=verbose)
            for key, value in fetched.items():
                aux.setdefault(key, value)
        elif mission == "chandra" and "fov" not in aux:
            fov = download_chandra_fov(obsid, raw_dir, verbose=verbose)
            if fov:
                aux["fov"] = fov
    except Exception as e:
        print(f"    Aux product retrieval failed ({type(e).__name__}): {e}")
    return aux


def _prep_with_masks(
    mission: str,
    obsid: str,
    raw_file: str | Path,
    aux: dict,
    xray_path: str | Path,
    out_name: str,
    *,
    cluster_ra: float | None,
    cluster_dec: float | None,
    smooth_arcsec: float,
    mask_sources: bool,
    center_guard: float,
    mask_regions: list | tuple,
    extra_guards: list | tuple = (),
    source_url: str | None = None,
    band_requested: str = "",
    band_actual: str = "",
    verbose: bool = True,
) -> tuple[dict, str | None]:
    """Run the masked preparation and return its manifest metadata.

    Gathers point sources (cached CSV first, then the OBSMLI list or a
    CSC query), applies the selection floors and the guard circles
    (cluster center plus ``extra_guards``, normally the BCG positions),
    appends any manual ``mask_regions`` circles, and hands everything
    to :func:`prepare_archival_image`.

    Returns
    -------
    (dict, str or None)
        The manifest ``prep`` block and the source-CSV path relative to
        ``xray_path`` (None when no source list was obtained).
    """
    arch_dir = os.path.join(str(xray_path), ARCHIVAL_SUBDIR)
    circles: list[tuple[float, float, float]] = []
    n_catalog = 0
    csv_rel = None

    if mask_sources:
        csv_name = f"sources_{mission}_{obsid}.csv"
        csv_path = os.path.join(arch_dir, csv_name)
        sources = load_sources_csv(csv_path)
        if sources is None:
            try:
                if mission == "xmm" and aux.get("srclist"):
                    sources = point_sources_from_obsmli(aux["srclist"])
                elif mission == "chandra":
                    ra_c, dec_c, radius = _image_center(raw_file)
                    sources = point_sources_from_csc(ra_c, dec_c, radius)
            except Exception as e:
                print(f"    Point-source lookup failed ({type(e).__name__}): {e} "
                      f"— continuing without source masks")
                sources = None

        if sources is not None and len(sources):
            guards = list(extra_guards)
            if cluster_ra is not None and cluster_dec is not None:
                guards.append((cluster_ra, cluster_dec, center_guard))
            selected = select_sources(sources, mission, guards=guards)
            if not os.path.isfile(csv_path):
                os.makedirs(arch_dir, exist_ok=True)
                save_sources_csv(csv_path, sources, selected)
            csv_rel = f"{ARCHIVAL_SUBDIR}/{csv_name}"

            ra_c, dec_c, _ = _image_center(raw_file)
            radii = source_mask_radii(sources, mission, pointing=(ra_c, dec_c))
            n_catalog = int(np.sum(selected))
            circles = [(float(r), float(d), float(rad))
                       for r, d, rad, keep in zip(sources["RA"], sources["Dec"],
                                                  radii, selected) if keep]

    for region in (mask_regions or ()):
        circles.append((float(region[0]), float(region[1]), float(region[2])))

    footprint_files = None
    if aux.get("expmaps"):
        footprint_files = {"expmaps": aux["expmaps"]}
    elif aux.get("fov"):
        footprint_files = {"fov": aux["fov"]}

    flat_exclude = None
    if cluster_ra is not None and cluster_dec is not None:
        flat_exclude = (cluster_ra, cluster_dec, DEFAULT_XRAY_QPB_EXCLUDE_ARCMIN)

    out_path = os.path.join(arch_dir, out_name)
    prepare_archival_image(
        raw_file,
        out_path,
        smooth_arcsec=smooth_arcsec,
        provenance={"mission": mission, "obsid": obsid, "source_url": source_url,
                    "band": band_actual},
        mask_circles=circles,
        footprint_files=footprint_files,
        flat_exclude=flat_exclude,
        verbose=verbose,
    )
    try:
        flattened = bool(fits.getval(out_path, "ARCHEXPC"))
    except Exception:
        flattened = False

    prep = {
        "smooth_arcsec": float(smooth_arcsec or 0.0),
        "mask_sources": bool(mask_sources),
        "mask_center_guard": float(center_guard or 0.0),
        "mask_regions": [[float(v) for v in reg] for reg in (mask_regions or ())],
        "band": band_requested,
        "n_sources_masked": n_catalog,
        "footprint": ("expmaps" if aux.get("expmaps")
                      else "fov" if aux.get("fov") else "none"),
        "exposure_flat": flattened,
    }
    return prep, csv_rel


def _reprep_from_cache(cluster, manifest: dict, verbose: bool = True) -> dict | None:
    """Re-prepare the cached archival image under the current settings.

    Uses the cached raw product and aux files (downloading any missing
    aux pieces), so a mask/smoothing config change never re-downloads
    the image itself. Returns the updated manifest, or None if the
    cache is unusable (the previous prepared image stays in place).
    """
    mission = str(manifest.get("mission", "")).lower()
    obsid = str(manifest.get("obsid", ""))
    raw_rel = manifest.get("raw_file")
    img_rel = manifest.get("filename")
    if not (mission and obsid and raw_rel and img_rel):
        return None
    raw_file = os.path.join(cluster.xray_path, raw_rel)
    if not os.path.isfile(raw_file):
        return None

    if verbose:
        print("  Re-preparing archival X-ray image (mask/smoothing settings changed)")
    params = _prep_params(cluster)
    band_actual = manifest.get("band") or ("broad" if mission == "chandra" else "full")
    aux = _ensure_aux_products(mission, obsid, os.path.dirname(raw_file),
                               manifest, cluster.xray_path, verbose=verbose)
    try:
        prep, csv_rel = _prep_with_masks(
            mission, obsid, raw_file, aux, cluster.xray_path,
            os.path.basename(img_rel),
            cluster_ra=cluster.ra, cluster_dec=cluster.dec,
            smooth_arcsec=params["smooth_arcsec"],
            mask_sources=params["mask_sources"],
            center_guard=params["mask_center_guard"],
            mask_regions=params["mask_regions"],
            extra_guards=_bcg_guards(cluster),
            source_url=manifest.get("source_url"),
            band_requested=params["band"],
            band_actual=band_actual,
            verbose=verbose,
        )
    except Exception as e:
        print(f"    Re-prep failed ({type(e).__name__}): {e} — keeping previous image")
        return None

    updated = dict(manifest)
    updated["smooth_arcsec"] = params["smooth_arcsec"]
    updated["prep"] = prep
    updated["aux_files"] = _aux_rel(aux, cluster.xray_path)
    if csv_rel:
        updated["sources_csv"] = csv_rel
    _write_manifest(cluster.xray_path, updated)
    return updated


# ====================================================================
# Orchestration
# ====================================================================

_FINDERS = {
    "chandra": find_chandra_observations,
    "xmm": find_xmm_observations,
}
_DOWNLOADERS = {
    "chandra": download_chandra_image,
    "xmm": download_xmm_image,
}
_CANDIDATES_TO_TRY = 3  # per mission, in case the best product is unavailable


def fetch_archival_xray(
    ra: float,
    dec: float,
    xray_path: str | Path,
    *,
    priority: tuple[str, ...] = DEFAULT_XRAY_ARCHIVAL_PRIORITY,
    radius_arcmin: float = DEFAULT_XRAY_ARCHIVAL_RADIUS_ARCMIN,
    smooth_arcsec: float = DEFAULT_XRAY_ARCHIVAL_SMOOTH_ARCSEC,
    mask_sources: bool = DEFAULT_XRAY_MASK_SOURCES,
    mask_center_guard: float = DEFAULT_XRAY_MASK_CENTER_GUARD_ARCMIN,
    mask_regions: list | tuple = (),
    guard_positions: list | tuple = (),
    band: str = DEFAULT_XRAY_ARCHIVAL_BAND,
    obsid: str | None = None,
    verbose: bool = True,
) -> dict | None:
    """Fetch the best archival X-ray image covering a position.

    Tries missions in ``priority`` order; within a mission, candidates are
    ranked by exposure and the first with a retrievable image product
    wins. The raw download, aux products (exposure maps / source list /
    fov1), prepared image, and manifest all land under
    ``{xray_path}/archival/``.

    Parameters
    ----------
    ra, dec : float
        Target position in degrees (ICRS). Also the center of the
        point-source guard region.
    xray_path : str or Path
        The cluster's ``Xray/`` directory.
    priority : tuple of str
        Mission preference order, e.g. ``("xmm", "chandra")``.
    radius_arcmin : float
        Observation search radius. [default: 15.0]
    smooth_arcsec : float
        Gaussian FWHM for image preparation. [default: 8.0]
    mask_sources : bool
        Mask cataloged point sources during preparation. [default: True]
    mask_center_guard : float
        Radius (arcmin) around the target within which catalog sources
        are never masked; 0 disables the guard. [default: 1.0]
    mask_regions : list of (ra, dec, radius_arcsec)
        Manual mask circles, applied unconditionally.
    guard_positions : list of (ra, dec, radius_arcmin)
        Additional protected circles (normally the BCG positions).
    band : str
        XMM energy band: ``"soft"`` co-adds the per-camera 0.5-2 keV
        products (falling back to full band when absent); ``"full"``
        uses the combined 0.2-12 keV OIMAGE directly. Chandra products
        are always the broad-band ``full_img2``. [default: "soft"]
    obsid : str or None
        Restrict candidates to this ObsID (e.g. when several pointings
        cover a multi-cluster field); None ranks all. [default: None]
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict or None
        The manifest record on success (its ``filename`` is relative to
        ``xray_path``), or None if no usable product was found.
    """
    xray_path = str(xray_path)
    arch_dir = os.path.join(xray_path, ARCHIVAL_SUBDIR)
    raw_dir = os.path.join(arch_dir, "raw")

    if verbose:
        print(f"  Searching archives for X-ray imaging "
              f"(priority: {', '.join(priority)}; radius {radius_arcmin:.1f}')")

    for mission in (str(m).lower() for m in priority):
        finder = _FINDERS.get(mission)
        downloader = _DOWNLOADERS.get(mission)
        if finder is None or downloader is None:
            print(f"    Unknown archival mission {mission!r} — skipping")
            continue

        try:
            candidates = finder(ra, dec, radius_arcmin=radius_arcmin)
        except Exception as e:
            print(f"    {mission} observation search failed ({type(e).__name__}): {e}")
            continue
        if obsid is not None:
            candidates = [c for c in candidates if c["obsid"].lstrip("0") == str(obsid).lstrip("0")]
        if not candidates:
            if verbose:
                print(f"    {mission}: no covering observations"
                      + (f" with ObsID {obsid}" if obsid is not None else ""))
            continue
        if verbose:
            best = candidates[0]
            print(f"    {mission}: {len(candidates)} candidate(s); best: "
                  f"ObsID {best['obsid']} ({best['target']}, {best['exposure_ks']:.1f} ks)")

        for candidate in candidates[:_CANDIDATES_TO_TRY]:
            try:
                os.makedirs(raw_dir, exist_ok=True)

                # XMM soft band: co-add per-camera 0.5-2 keV products
                # (with band-matched expmaps); fall back to the combined
                # full-band OIMAGE when the PPS lacks band images.
                raw_file = source_url = None
                band_expmaps: list = []
                band_actual = "broad" if mission == "chandra" else "full"
                if mission == "xmm" and band == "soft":
                    soft = download_xmm_soft_image(candidate["obsid"], raw_dir,
                                                   verbose=verbose)
                    if soft is not None:
                        raw_file, source_url, band_expmaps = soft
                        band_actual = "soft"
                    elif verbose:
                        print(f"    ObsID {candidate['obsid']}: no band images — "
                              f"falling back to full-band OIMAGE")
                if raw_file is None:
                    downloaded = downloader(candidate["obsid"], raw_dir, verbose=verbose)
                    if downloaded is None:
                        if verbose:
                            print(f"    ObsID {candidate['obsid']}: no image product — trying next")
                        continue
                    raw_file, source_url = downloaded

                aux: dict = {}
                if mission == "xmm":
                    aux = download_xmm_aux(candidate["obsid"], raw_dir,
                                           include_expmaps=not band_expmaps,
                                           verbose=verbose)
                    if band_expmaps:
                        aux["expmaps"] = band_expmaps
                elif mission == "chandra":
                    fov = download_chandra_fov(candidate["obsid"], raw_dir, verbose=verbose)
                    if fov:
                        aux["fov"] = fov

                out_name = f"{mission}_{candidate['obsid']}_image.fits"
                prep, csv_rel = _prep_with_masks(
                    mission, candidate["obsid"], raw_file, aux, xray_path, out_name,
                    cluster_ra=ra, cluster_dec=dec,
                    smooth_arcsec=smooth_arcsec,
                    mask_sources=mask_sources,
                    center_guard=mask_center_guard,
                    mask_regions=mask_regions,
                    extra_guards=guard_positions,
                    source_url=source_url,
                    band_requested=band,
                    band_actual=band_actual,
                    verbose=verbose,
                )

                manifest = {
                    "mission": mission,
                    "obsid": candidate["obsid"],
                    "filename": f"{ARCHIVAL_SUBDIR}/{out_name}",
                    "raw_file": f"{ARCHIVAL_SUBDIR}/raw/{raw_file.name}",
                    "band": band_actual,
                    "source_url": source_url,
                    "target": candidate.get("target", ""),
                    "instrument": candidate.get("instrument", ""),
                    "exposure_ks": float(candidate.get("exposure_ks") or 0.0),
                    "obs_date": candidate.get("obs_date", ""),
                    "sep_arcmin": candidate.get("sep_arcmin"),
                    "retrieved": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "smooth_arcsec": float(smooth_arcsec or 0.0),
                    "prep": prep,
                    "aux_files": _aux_rel(aux, xray_path),
                    "note": "Archival quick-look counts image; not exposure-corrected.",
                }
                if csv_rel:
                    manifest["sources_csv"] = csv_rel
                _write_manifest(xray_path, manifest)
                return manifest
            except Exception as e:
                print(f"    {mission} ObsID {candidate['obsid']} failed "
                      f"({type(e).__name__}): {e}")
                continue

    print("    No archival X-ray image available")
    return None


def resolve_xray_file(cluster, *, fetch: bool = False, verbose: bool = True) -> str | None:
    """Locate the X-ray image for a cluster.

    Resolution order:
      1. The configured/official file at ``cluster.xray_file``
      2. A previously fetched archival image (via the cache manifest);
         when ``fetch=True`` and the mask/smoothing settings no longer
         match the manifest, the image is re-prepared from the cached
         raw product first
      3. A fresh archival fetch (only when ``fetch=True`` and the
         cluster's ``xray_archival`` flag is on)

    When an archival image is used, ``cluster.xray_filename`` is updated
    in-memory so every downstream ``cluster.xray_file`` consumer in the
    same run picks it up; config.yaml is never modified.

    Parameters
    ----------
    cluster : Cluster
        Cluster with ``xray_file``/``xray_path`` and the ``xray_archival*``
        attributes.
    fetch : bool
        Allow a network fetch on cache miss. Keep False outside the xray
        stage so plotting helpers never trigger downloads. [default: False]
    verbose : bool
        Print provenance messages.

    Returns
    -------
    str or None
        Path to an existing X-ray FITS image, or None.
    """
    manifest = load_manifest(cluster.xray_path)
    archival_name = (manifest or {}).get("filename")

    # 1. Official / explicitly configured product always wins — unless it IS
    #    the manifest-managed archival product (in-memory redirect from an
    #    earlier resolve, or an archival path saved to config), which must
    #    still go through the staleness check below
    if os.path.isfile(cluster.xray_file) and cluster.xray_filename != archival_name:
        return cluster.xray_file

    # 2. Cached archival product (re-prepared if settings changed). An XMM
    #    band change can't be honored by a re-prep — the cached raw product
    #    is the wrong band — so it falls through to a fresh fetch instead
    #    (the request is compared against the prep record, which stores the
    #    *requested* band, so a full-band fallback never re-fetches).
    if manifest and archival_name:
        cached = os.path.join(cluster.xray_path, manifest["filename"])
        if os.path.isfile(cached):
            params = _prep_params(cluster)
            band_changed = (
                fetch
                and getattr(cluster, "xray_archival", False)
                and str(manifest.get("mission", "")).lower() == "xmm"
                and params["band"] != (manifest.get("prep") or {}).get("band", "full")
            )
            if not band_changed:
                if fetch and not _prep_is_current(manifest, params, cluster.xray_path):
                    updated = _reprep_from_cache(cluster, manifest, verbose=verbose)
                    if updated:
                        manifest = updated
                cluster.xray_filename = manifest["filename"]
                if verbose:
                    print(f"  Using archival X-ray: {str(manifest.get('mission', '?')).upper()} "
                          f"ObsID {manifest.get('obsid', '?')} "
                          f"({manifest.get('target', '')}, {manifest.get('exposure_ks', 0):.1f} ks) "
                          f"— quick-look, not exposure-corrected")
                return cached
            if verbose:
                print(f"  Archival band changed ({(manifest.get('prep') or {}).get('band', 'full')} "
                      f"-> {params['band']}) — re-fetching band products")

    # 3. Fresh fetch (xray stage only)
    if fetch and getattr(cluster, "xray_archival", False):
        if cluster.ra is None or cluster.dec is None:
            print("  Archival X-ray lookup skipped: cluster has no coordinates")
            return None
        params = _prep_params(cluster)
        manifest = fetch_archival_xray(
            cluster.ra,
            cluster.dec,
            cluster.xray_path,
            priority=getattr(cluster, "xray_archival_priority", DEFAULT_XRAY_ARCHIVAL_PRIORITY),
            radius_arcmin=getattr(cluster, "xray_archival_radius", DEFAULT_XRAY_ARCHIVAL_RADIUS_ARCMIN)
            or DEFAULT_XRAY_ARCHIVAL_RADIUS_ARCMIN,
            smooth_arcsec=params["smooth_arcsec"],
            mask_sources=params["mask_sources"],
            mask_center_guard=params["mask_center_guard"],
            mask_regions=params["mask_regions"],
            guard_positions=_bcg_guards(cluster),
            band=params["band"],
            obsid=getattr(cluster, "xray_archival_obsid", None),
            verbose=verbose,
        )
        if manifest:
            cluster.xray_filename = manifest["filename"]
            return os.path.join(cluster.xray_path, manifest["filename"])

    return None
