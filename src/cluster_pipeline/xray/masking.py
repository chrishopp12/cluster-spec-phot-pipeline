#!/usr/bin/env python3
"""
masking.py

Archival X-ray Masking: Point Sources, Detector Footprints, Masked Smoothing
---------------------------------------------------------

Cleans the raw archival counts images fetched by ``xray/archives.py``
before they are smoothed into Stage 8 drop-ins. Three concerns:

1. Point sources: AGN (and bright stars) appear as compact islands in
   the smoothed counts maps and masquerade as substructure in the
   contour overlays. Sources come from the mission's own detection
   lists — the per-observation EPIC PPS source list (``OBSMLI``) for
   XMM, and the Chandra Source Catalog (CSC 2, via HEASARC) for
   Chandra — filtered to point-like detections so real extended
   emission (e.g. a neighboring subcluster) is never masked.

2. Detector footprints: chip gaps and off-detector sky are zero-count
   regions indistinguishable from Poisson zeros pixel-by-pixel. The
   footprint is reconstructed from the per-instrument PPS exposure
   maps (XMM: a pixel is dead only where *all* EPIC cameras have zero
   exposure) or the ``fov1`` chip polygons (Chandra).

3. Masked smoothing: plain Gaussian smoothing drags masked zeros into
   neighboring emission. Normalized convolution excludes masked pixels
   from the kernel average and interpolates across them instead.

Key functions:
  - point_sources_from_obsmli()  Parse an EPIC OBSMLI source list
  - point_sources_from_csc()     Query CSC 2 point sources (network)
  - select_sources()             Apply det/flux/extent floors + user veto
  - source_mask_radii()          Per-source mask radii (PSF/off-axis/flux)
  - build_circle_mask()          Rasterize source circles onto a grid
  - footprint_from_expmaps()     XMM footprint: union of EPIC exposure
  - footprint_from_fov()         Chandra footprint: fov1 chip polygons
  - masked_smoothing()           Normalized-convolution Gaussian smooth
  - load_sources_csv() / save_sources_csv()   Offline source-list cache

Source-list CSV convention (``Xray/archival/sources_{mission}_{obsid}.csv``):
  Columns RA, Dec, flux, det_stat, extent_arcsec, use. All catalog
  detections are written; ``use`` starts at 1 for rows passing the
  default floors, 0 otherwise. Selection is recomputed from the floors
  on every prep, then ``use == 0`` acts as a per-source veto and
  ``use == 2`` forces masking regardless of the floors — so individual
  sources can be toggled by editing the CSV, no re-query needed.

Requirements:
  - numpy, pandas, astropy, matplotlib (Path rasterization only);
    astroquery (CSC query only, imported lazily)

Notes:
  - Import layering: xray/ -> models, io, utils only.
  - All masks are boolean arrays in image-pixel space; True = masked
    (bad) for circle masks, True = on-detector (good) for footprints.
  - Everything degrades gracefully: missing aux products or a failed
    catalog query mean "no mask", never a failed prep.
"""

from __future__ import annotations

from pathlib import Path as FilePath

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u
from matplotlib.path import Path as PolyPath
from scipy import ndimage

from cluster_pipeline.constants import (
    DEFAULT_XRAY_EXPOSURE_FLOOR,
    DEFAULT_XRAY_MASK_DET_FLOOR,
    DEFAULT_XRAY_MASK_FLUX_FLOOR,
    DEFAULT_XRAY_MASK_MAX_EXTENT_ARCSEC,
    DEFAULT_XRAY_MASK_OFFAXIS_GROWTH,
    DEFAULT_XRAY_MASK_RADIUS_ARCSEC,
    DEFAULT_XRAY_MASK_RADIUS_FLUX_REF,
    DEFAULT_XRAY_MASK_RADIUS_MAX_SCALE,
    DEFAULT_XRAY_MOS_WEIGHT,
)
from cluster_pipeline.utils.coordinates import make_skycoord
from cluster_pipeline.xray.image import smoothing

SOURCES_CSV_COLUMNS = ["RA", "Dec", "flux", "det_stat", "extent_arcsec", "use"]

# Chip gaps are a few pixels wide at the archives' ~4"/pix sky binning; a
# morphological closing with this disk radius seals them (they are open to
# the sky at the detector edge, so plain hole-filling cannot)
_GAP_CLOSE_PIX = 5

# Chandra's dither smears partial exposure ~2 px past the nominal fov1 chip
# edges; eroding the polygon footprint puts that penumbra in the
# interpolated zone instead of leaving a depressed rim along every gap
_FOV_ERODE_PIX = 2


def _pixscale_arcsec(wcs: WCS) -> float:
    """Image pixel scale in arcsec/pixel (first celestial axis)."""
    return float(np.abs(wcs.proj_plane_pixel_scales()[0]).to_value(u.arcsec))


# ====================================================================
# Point-source lists
# ====================================================================

def point_sources_from_obsmli(srclist_path: str | FilePath) -> pd.DataFrame:
    """Read point-source candidates from an EPIC PPS OBSMLI source list.

    The OBSMLI product is the ``emldetect`` detection list for exactly
    this observation, so every entry corresponds to a feature actually
    present in the image.

    Parameters
    ----------
    srclist_path : str or Path
        The ``P{obsid}EPX000OBSMLI0000.FTZ`` product.

    Returns
    -------
    pandas.DataFrame
        One row per detection with columns RA, Dec, flux (EP total-band,
        erg/s/cm^2), det_stat (EP_DET_ML likelihood), extent_arcsec
        (EP_EXTENT; 0 = point-like).
    """
    with fits.open(srclist_path) as hdul:
        names = [h.name for h in hdul]
        tab = hdul["SRCLIST"] if "SRCLIST" in names else hdul[1]
        data = tab.data
        cols = tab.columns.names

    def col(name, default=0.0):
        if name in cols:
            return np.asarray(data[name], dtype=float)
        return np.full(len(data), default)

    return pd.DataFrame({
        "RA": col("RA", np.nan),
        "Dec": col("DEC", np.nan),
        "flux": col("EP_TOT_FLUX"),
        "det_stat": col("EP_DET_ML"),
        "extent_arcsec": col("EP_EXTENT"),
    })


def point_sources_from_csc(
    ra: float,
    dec: float,
    radius_arcmin: float,
    timeout: float = 60,
) -> pd.DataFrame:
    """Query CSC 2 (via HEASARC) for sources around a position.

    Parameters
    ----------
    ra, dec : float
        Search center in degrees (normally the image center, so the
        query covers the whole detector footprint).
    radius_arcmin : float
        Cone search radius.
    timeout : float
        Query timeout hint in seconds.

    Returns
    -------
    pandas.DataFrame
        Same schema as :func:`point_sources_from_obsmli`; ``det_stat``
        is the CSC ``significance`` and ``extent_arcsec`` is 0 for
        ``extent_flag == 'F'`` rows, NaN (never maskable) otherwise.
    """
    # Lazy import: astroquery is slow to import and only needed here
    from astroquery.heasarc import Heasarc

    coord = make_skycoord([ra], [dec])[0]
    table = Heasarc.query_region(
        coord, catalog="csc", radius=radius_arcmin * u.arcmin,
        columns="name,ra,dec,significance,extent_flag,b_flux_ap",
    )
    if table is None or len(table) == 0:
        return pd.DataFrame(columns=["RA", "Dec", "flux", "det_stat", "extent_arcsec"])

    extent_flag = np.array([str(f).strip().upper() for f in table["extent_flag"]])
    return pd.DataFrame({
        "RA": np.asarray(table["ra"], dtype=float),
        "Dec": np.asarray(table["dec"], dtype=float),
        "flux": np.nan_to_num(np.asarray(table["b_flux_ap"], dtype=float)),
        "det_stat": np.nan_to_num(np.asarray(table["significance"], dtype=float)),
        "extent_arcsec": np.where(extent_flag == "F", 0.0, np.nan),
    })


def select_sources(
    sources: pd.DataFrame,
    mission: str,
    *,
    guards: list | tuple = (),
) -> np.ndarray:
    """Decide which catalog sources to mask.

    A source is masked when it is point-like (extent below the
    mission's compactness ceiling), detected above the significance and
    flux floors, and outside every guard circle. A ``use`` column
    overrides everything per source: 0 vetoes, 2 forces (even inside a
    guard).

    Parameters
    ----------
    sources : pandas.DataFrame
        Rows with columns RA, Dec, flux, det_stat, extent_arcsec and
        optionally use.
    mission : str
        "xmm" or "chandra" (selects the default floors).
    guards : iterable of (ra, dec, radius_arcmin)
        Protected sky circles — the cluster center and the BCG
        positions, so a compact cool core or an ``emldetect``
        point-like fit to a cluster peak is never auto-masked.

    Returns
    -------
    numpy.ndarray of bool
        True for rows that should be masked.
    """
    if len(sources) == 0:
        return np.zeros(0, dtype=bool)

    key = str(mission).upper()
    det_floor = DEFAULT_XRAY_MASK_DET_FLOOR.get(key, 0.0)
    flux_floor = DEFAULT_XRAY_MASK_FLUX_FLOOR.get(key, 0.0)
    max_extent = DEFAULT_XRAY_MASK_MAX_EXTENT_ARCSEC

    ra = np.asarray(sources["RA"], dtype=float)
    dec = np.asarray(sources["Dec"], dtype=float)
    extent = np.nan_to_num(np.asarray(sources["extent_arcsec"], dtype=float), nan=np.inf)
    selected = (
        (extent < max_extent)
        & (np.asarray(sources["det_stat"], dtype=float) >= det_floor)
        & (np.asarray(sources["flux"], dtype=float) >= flux_floor)
        & np.isfinite(ra)
        & np.isfinite(dec)
    )

    if selected.any() and len(guards):
        src = make_skycoord(np.where(np.isfinite(ra), ra, 0.0),
                            np.where(np.isfinite(dec), dec, 0.0))
        for g_ra, g_dec, g_arcmin in guards:
            if not g_arcmin or g_arcmin <= 0:
                continue
            center = make_skycoord([g_ra], [g_dec])[0]
            sep = src.separation(center).to_value(u.arcmin)
            selected &= sep > g_arcmin

    if "use" in sources.columns:
        use = np.nan_to_num(np.asarray(sources["use"], dtype=float), nan=1.0)
        selected = np.where(use == 0, False, np.where(use == 2, True, selected))

    return selected.astype(bool)


def source_mask_radii(
    sources: pd.DataFrame,
    mission: str,
    pointing: tuple[float, float] | None = None,
) -> np.ndarray:
    """Compute per-source mask radii in arcsec.

    Radius model: a mission base radius (the PSF core), grown
    quadratically with off-axis angle (dominant for Chandra, whose PSF
    degrades strongly off-axis) and scaled with sqrt(flux) so bright
    sources with visible wings get wider masks. Any fitted extent is
    added on top.

    Parameters
    ----------
    sources : pandas.DataFrame
        Rows with columns RA, Dec, flux, extent_arcsec.
    mission : str
        "xmm" or "chandra".
    pointing : (float, float) or None
        Pointing RA/Dec (deg) for the off-axis term; None disables it.

    Returns
    -------
    numpy.ndarray
        Mask radius per source (arcsec).
    """
    key = str(mission).upper()
    base = DEFAULT_XRAY_MASK_RADIUS_ARCSEC.get(key, 15.0)
    growth = DEFAULT_XRAY_MASK_OFFAXIS_GROWTH.get(key, 0.0)
    flux_ref = DEFAULT_XRAY_MASK_RADIUS_FLUX_REF.get(key, np.inf)

    radii = np.full(len(sources), float(base))

    if pointing is not None and growth > 0 and len(sources):
        src = make_skycoord(sources["RA"].to_numpy(), sources["Dec"].to_numpy())
        center = make_skycoord([pointing[0]], [pointing[1]])[0]
        theta = src.separation(center).to_value(u.arcmin)
        radii += growth * theta**2

    if np.isfinite(flux_ref) and flux_ref > 0 and len(sources):
        flux = np.nan_to_num(np.asarray(sources["flux"], dtype=float))
        scale = np.sqrt(np.maximum(flux / flux_ref, 1.0))
        radii *= np.minimum(scale, DEFAULT_XRAY_MASK_RADIUS_MAX_SCALE)

    radii += np.nan_to_num(np.asarray(sources["extent_arcsec"], dtype=float))
    return radii


def build_circle_mask(
    shape: tuple[int, int],
    wcs: WCS,
    ras: np.ndarray,
    decs: np.ndarray,
    radii_arcsec: np.ndarray,
) -> np.ndarray:
    """Rasterize sky circles onto an image pixel grid.

    Parameters
    ----------
    shape : (int, int)
        Image shape (ny, nx).
    wcs : astropy.wcs.WCS
        Celestial WCS of the image.
    ras, decs : array-like
        Circle centers in degrees.
    radii_arcsec : array-like
        Circle radii in arcsec.

    Returns
    -------
    numpy.ndarray of bool
        True inside any circle.
    """
    ny, nx = shape
    mask = np.zeros(shape, dtype=bool)
    if len(np.atleast_1d(ras)) == 0:
        return mask

    pixscale = _pixscale_arcsec(wcs)
    xs, ys = wcs.wcs_world2pix(np.atleast_1d(ras), np.atleast_1d(decs), 0)

    for x0, y0, r_arcsec in zip(xs, ys, np.atleast_1d(radii_arcsec)):
        r_pix = float(r_arcsec) / pixscale
        if not (np.isfinite(x0) and np.isfinite(y0) and r_pix > 0):
            continue
        # Only rasterize within the circle's bounding box
        x_lo, x_hi = int(np.floor(x0 - r_pix)), int(np.ceil(x0 + r_pix)) + 1
        y_lo, y_hi = int(np.floor(y0 - r_pix)), int(np.ceil(y0 + r_pix)) + 1
        x_lo, x_hi = max(x_lo, 0), min(x_hi, nx)
        y_lo, y_hi = max(y_lo, 0), min(y_hi, ny)
        if x_lo >= x_hi or y_lo >= y_hi:
            continue
        yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
        mask[y_lo:y_hi, x_lo:x_hi] |= (xx - x0) ** 2 + (yy - y0) ** 2 <= r_pix**2

    return mask


# ====================================================================
# Detector footprints
# ====================================================================

def footprint_from_expmaps(
    expmap_paths: list[str | FilePath],
    shape: tuple[int, int],
    verbose: bool = True,
) -> np.ndarray | None:
    """Build an XMM detector footprint from EPIC exposure maps.

    The PPS full-band exposure maps (M1/M2/PN) share the combined
    image's sky grid, so the footprint is a plain elementwise union: a
    pixel is off-detector only where every camera has zero exposure —
    PN chip gaps covered by the MOS cameras stay valid.

    Parameters
    ----------
    expmap_paths : list of str or Path
        Per-instrument EXPMAP products.
    shape : (int, int)
        Expected image shape; mismatched maps are skipped with a warning.
    verbose : bool
        Print skip warnings.

    Returns
    -------
    numpy.ndarray of bool or None
        True on-detector, or None if no usable exposure map was found.
    """
    footprint = None
    for path in expmap_paths:
        try:
            with fits.open(path) as hdul:
                hdu = next((h for h in hdul if h.data is not None), None)
                if hdu is None:
                    continue
                data = np.squeeze(np.asarray(hdu.data, dtype=float))
        except Exception as e:
            if verbose:
                print(f"    Exposure map unreadable ({type(e).__name__}): {path}")
            continue
        if data.shape != tuple(shape):
            if verbose:
                print(f"    Exposure map grid mismatch {data.shape} != {tuple(shape)} "
                      f"— skipping {FilePath(path).name}")
            continue
        good = np.nan_to_num(data) > 0
        footprint = good if footprint is None else (footprint | good)
    return footprint


def exposure_flat_from_expmaps(
    expmap_paths: list[str | FilePath],
    shape: tuple[int, int],
    mos_weight: float = DEFAULT_XRAY_MOS_WEIGHT,
    verbose: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Relative EPIC exposure map for flat-fielding a combined counts image.

    Sums the per-camera full-band exposure maps with MOS down-weighted
    to its sensitivity relative to PN (the combined image is a plain
    counts sum, so a pixel missing PN loses far more counts than
    exposure seconds), then normalizes by the on-detector median. The
    counts image divided by this flat is stripe- and vignetting-free
    but keeps its counts-like scale at field center.

    Parameters
    ----------
    expmap_paths : list of str or Path
        Per-instrument EXPMAP products (camera read from INSTRUME).
    shape : (int, int)
        Expected image shape; mismatched maps are skipped with a warning.
    mos_weight : float
        MOS-camera weight relative to PN. [default: 0.4]
    verbose : bool
        Print skip warnings.

    Returns
    -------
    (numpy.ndarray or None, numpy.ndarray or None)
        The median-normalized relative exposure and the boolean
        footprint (any camera looking), or (None, None) if no usable
        exposure map was found.
    """
    total = None
    for path in expmap_paths:
        try:
            with fits.open(path) as hdul:
                hdu = next((h for h in hdul if h.data is not None), None)
                if hdu is None:
                    continue
                data = np.squeeze(np.asarray(hdu.data, dtype=float))
                instrume = str(hdu.header.get("INSTRUME", "")).strip().upper()
        except Exception as e:
            if verbose:
                print(f"    Exposure map unreadable ({type(e).__name__}): {path}")
            continue
        if data.shape != tuple(shape):
            if verbose:
                print(f"    Exposure map grid mismatch {data.shape} != {tuple(shape)} "
                      f"— skipping {FilePath(path).name}")
            continue
        weight = 1.0 if instrume == "EPN" else mos_weight
        data = np.nan_to_num(data) * weight
        total = data if total is None else total + data

    if total is None:
        return None, None
    footprint = total > 0
    if not footprint.any():
        return None, None
    flat = total / np.median(total[footprint])
    return flat, footprint


def flatten_exposure(
    data: np.ndarray,
    flat: np.ndarray,
    footprint: np.ndarray,
    floor: float = DEFAULT_XRAY_EXPOSURE_FLOOR,
    exclude: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Flat-field a counts image, splitting off the particle background.

    EPIC counts are approximately ``sky * exposure + particles``, and
    the particle component is not vignetted — dividing everything by
    the exposure over-brightens the field edges. The particle level is
    estimated from the mean counts in low- vs high-relative-exposure
    bands (two equations, two unknowns), the vignetted part alone is
    flattened, and the particle level is added back so the image stays
    counts-like at field center.

    Parameters
    ----------
    data : numpy.ndarray
        Raw counts image.
    flat : numpy.ndarray
        Median-normalized relative exposure
        (:func:`exposure_flat_from_expmaps`).
    footprint : numpy.ndarray of bool
        On-detector pixels.
    floor : float
        Below this relative exposure the division is unreliable; those
        pixels are reported for interpolation instead.
    exclude : (x_pix, y_pix, radius_pix) or None
        Region to exclude from the band statistics (the cluster, whose
        emission would bias the particle estimate low).

    Returns
    -------
    (numpy.ndarray, numpy.ndarray, float)
        The corrected image (0 off-footprint, clipped at 0), the
        low-exposure pixels to interpolate, and the estimated particle
        level (counts/pixel; 0.0 means pure division was applied).
    """
    stats_ok = footprint & (flat >= floor)
    if exclude is not None:
        x0, y0, r_pix = exclude
        yy, xx = np.mgrid[:data.shape[0], :data.shape[1]]
        stats_ok &= (xx - x0) ** 2 + (yy - y0) ** 2 > r_pix**2

    particles = 0.0
    lo = stats_ok & (flat < 0.6)
    hi = stats_ok & (flat >= 0.9)
    if lo.sum() > 500 and hi.sum() > 500:
        c_lo, f_lo = float(np.mean(data[lo])), float(np.mean(flat[lo]))
        c_hi, f_hi = float(np.mean(data[hi])), float(np.mean(flat[hi]))
        if f_hi - f_lo > 0.05:
            particles = (c_lo * f_hi - c_hi * f_lo) / (f_hi - f_lo)
            particles = float(np.clip(particles, 0.0, min(c_lo, c_hi)))

    corrected = np.where(
        footprint,
        (data - particles) / np.maximum(flat, floor) + particles,
        0.0,
    )
    corrected = np.maximum(corrected, 0.0)
    lowexp = footprint & (flat < floor)
    return corrected, lowexp, particles


def footprint_from_fov(
    fov_path: str | FilePath,
    shape: tuple[int, int],
    wcs: WCS,
) -> np.ndarray | None:
    """Build a Chandra detector footprint from the fov1 chip polygons.

    The ``fov1`` product stores one sky polygon per active CCD in
    0.492" sky-pixel coordinates (with the WCS attached to the X/Y
    table columns). Each polygon is converted to image pixels and
    rasterized; chip gaps are simply the area between polygons. The
    result is eroded by ``_FOV_ERODE_PIX`` so the dither penumbra
    along chip edges is interpolated with the gap proper.

    Parameters
    ----------
    fov_path : str or Path
        The ``acisf{obsid}*_fov1.fits(.gz)`` product.
    shape : (int, int)
        Image shape (ny, nx).
    wcs : astropy.wcs.WCS
        Celestial WCS of the image.

    Returns
    -------
    numpy.ndarray of bool or None
        True on any chip, or None if the product cannot be parsed.
    """
    try:
        with fits.open(fov_path) as hdul:
            names = [h.name for h in hdul]
            tab = hdul["FOV"] if "FOV" in names else hdul[1]
            header = tab.header
            data = tab.data

        # WCS attached to the X/Y table columns (TCTYPn/TCRVLn/...)
        col_wcs = WCS(naxis=2)
        col_wcs.wcs.ctype = [header["TCTYP1"], header["TCTYP2"]]
        col_wcs.wcs.crval = [header["TCRVL1"], header["TCRVL2"]]
        col_wcs.wcs.crpix = [header["TCRPX1"], header["TCRPX2"]]
        col_wcs.wcs.cdelt = [header["TCDLT1"], header["TCDLT2"]]

        ny, nx = shape
        footprint = np.zeros(shape, dtype=bool)
        for row in data:
            x = np.asarray(row["X"], dtype=float)
            y = np.asarray(row["Y"], dtype=float)
            good = np.isfinite(x) & np.isfinite(y)
            if good.sum() < 3:
                continue
            ra, dec = col_wcs.wcs_pix2world(x[good], y[good], 1)
            px, py = wcs.wcs_world2pix(ra, dec, 0)

            # Rasterize within the polygon's bounding box only
            x_lo = max(int(np.floor(px.min())), 0)
            x_hi = min(int(np.ceil(px.max())) + 1, nx)
            y_lo = max(int(np.floor(py.min())), 0)
            y_hi = min(int(np.ceil(py.max())) + 1, ny)
            if x_lo >= x_hi or y_lo >= y_hi:
                continue
            yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
            points = np.column_stack([xx.ravel(), yy.ravel()])
            inside = PolyPath(np.column_stack([px, py])).contains_points(points)
            footprint[y_lo:y_hi, x_lo:x_hi] |= inside.reshape(yy.shape)

        if footprint.any() and _FOV_ERODE_PIX > 0:
            footprint = ndimage.binary_erosion(footprint,
                                               iterations=_FOV_ERODE_PIX)
        return footprint if footprint.any() else None
    except Exception:
        return None


# ====================================================================
# Masked smoothing
# ====================================================================

def masked_smoothing(
    img: np.ndarray,
    kernel_std: float,
    bad: np.ndarray | None = None,
    footprint: np.ndarray | None = None,
) -> np.ndarray:
    """Gaussian-smooth an image, interpolating across masked pixels.

    Normalized convolution: the image (with masked pixels zeroed) and
    the good-pixel indicator are smoothed with the same kernel and
    divided, so masked pixels are excluded from the local average
    instead of dragging it toward zero. Holes wider than the kernel
    (a 20" source mask vs an 8" smoothing kernel, or a chip gap) are
    filled by repeating the normalized convolution at progressively
    doubled kernel widths, i.e. each unbridged pixel receives the mean
    of the nearest surrounding good data.

    The detector outline is treated in two parts: narrow chip gaps
    (sealed by a morphological closing of the footprint, since they
    open onto the sky at the detector edge) are interpolated like any
    other masked pixel, while sky outside the closed outline is
    restored to exactly 0: downstream contour statistics identify the
    detector interior by the exact-zero exterior.

    Parameters
    ----------
    img : numpy.ndarray
        Input 2D image.
    kernel_std : float
        Gaussian kernel standard deviation in pixels; <= 0 skips
        smoothing (masked pixels are just zeroed).
    bad : numpy.ndarray of bool or None
        Pixels to exclude and interpolate across (point sources).
    footprint : numpy.ndarray of bool or None
        On-detector pixels (True = a camera looked here).

    Returns
    -------
    numpy.ndarray
        Smoothed image, same shape as input.
    """
    data = np.nan_to_num(np.asarray(img, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    good = np.ones(data.shape, dtype=bool)
    if footprint is not None:
        good &= footprint.astype(bool)
    if bad is not None:
        good &= ~bad.astype(bool)

    # On-detector sky including chip gaps; everything else is
    # off-detector and stays exactly 0. Closing seals gaps that reach
    # the detector edge; fill_holes catches fully enclosed ones.
    if footprint is not None:
        span = np.arange(-_GAP_CLOSE_PIX, _GAP_CLOSE_PIX + 1)
        disk = span[:, None] ** 2 + span[None, :] ** 2 <= _GAP_CLOSE_PIX**2
        interior = ndimage.binary_closing(footprint.astype(bool), structure=disk)
        interior = ndimage.binary_fill_holes(interior)
    else:
        interior = np.ones(data.shape, dtype=bool)

    if kernel_std is None or kernel_std <= 0:
        out = np.where(good, data, 0.0)
        out[~interior] = 0.0
        return out

    num = smoothing(np.where(good, data, 0.0), kernel_std, fill=False)
    den = smoothing(good.astype(float), kernel_std, fill=False)
    out = np.zeros_like(num)
    ok = den > 1e-3
    out[ok] = num[ok] / den[ok]

    # Multi-scale fill for holes the kernel could not bridge
    remaining = interior & ~ok
    if remaining.any():
        base = np.where(good, data, 0.0)
        weights = good.astype(float)
        fill_std = max(float(kernel_std), 1.0)
        for _ in range(8):
            fill_std *= 2.0
            num_fill = ndimage.gaussian_filter(base, fill_std, mode="constant")
            den_fill = ndimage.gaussian_filter(weights, fill_std, mode="constant")
            fillable = remaining & (den_fill > 1e-3)
            out[fillable] = num_fill[fillable] / den_fill[fillable]
            remaining &= ~fillable
            if not remaining.any():
                break

    out[~interior] = 0.0
    return out


# ====================================================================
# Source-list CSV cache
# ====================================================================

def save_sources_csv(path: str | FilePath, sources: pd.DataFrame,
                     selected: np.ndarray | None = None) -> None:
    """Write the source-list cache CSV (all detections, with use flags).

    Parameters
    ----------
    path : str or Path
        Destination CSV.
    sources : pandas.DataFrame
        Catalog rows (RA, Dec, flux, det_stat, extent_arcsec).
    selected : numpy.ndarray of bool or None
        Initial ``use`` flags; defaults to all 1.
    """
    out = sources.copy()
    if "use" not in out.columns:
        out["use"] = 1
    if selected is not None and len(selected) == len(out):
        out["use"] = np.asarray(selected, dtype=int)
    out.to_csv(path, index=False, columns=[c for c in SOURCES_CSV_COLUMNS
                                           if c in out.columns])


def load_sources_csv(path: str | FilePath) -> pd.DataFrame | None:
    """Read a cached source list, or None if absent/unreadable."""
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if not {"RA", "Dec"}.issubset(df.columns):
        return None
    return df
