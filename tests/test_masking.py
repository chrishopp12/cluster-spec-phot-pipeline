"""Tests for xray/masking.py — point-source masks, footprints, masked smoothing.

All offline: synthetic FITS products and DataFrames only. The CSC
catalog query is exercised implicitly by the live archive tests in
test_archives.py.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from cluster_pipeline.xray import masking
from cluster_pipeline.xray.image import smoothing


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _make_wcs(pixscale_arcsec=4.0, ra=154.28, dec=59.56, shape=(64, 64)):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.cdelt = [-pixscale_arcsec / 3600.0, pixscale_arcsec / 3600.0]
    return w


def _sources(**overrides):
    """One-row source table with maskable defaults (XMM floors)."""
    row = {"RA": 154.30, "Dec": 59.60, "flux": 1e-13,
           "det_stat": 50.0, "extent_arcsec": 0.0}
    row.update(overrides)
    return pd.DataFrame([row])


def _write_expmap(path, shape, good_slice):
    data = np.zeros(shape)
    data[good_slice] = 100.0
    fits.writeto(path, data, _make_wcs(shape=shape).to_header(), overwrite=True)
    return path


def _write_fov(path, wcs, polygons, pad_to=12):
    """Synthetic fov1: polygons in 1-based pixel coords of ``wcs``."""
    n_poly = len(polygons)
    x = np.full((n_poly, pad_to), np.nan)
    y = np.full((n_poly, pad_to), np.nan)
    for i, poly in enumerate(polygons):
        x[i, :len(poly)] = [p[0] for p in poly]
        y[i, :len(poly)] = [p[1] for p in poly]
    hdu = fits.BinTableHDU.from_columns(fits.ColDefs([
        fits.Column(name="X", format=f"{pad_to}D", array=x),
        fits.Column(name="Y", format=f"{pad_to}D", array=y),
        fits.Column(name="SHAPE", format="16A", array=np.array(["Polygon"] * n_poly)),
        fits.Column(name="CCD_ID", format="1I", array=np.arange(n_poly)),
    ]), name="FOV")
    for axis, (ctype, crval, crpix, cdelt) in enumerate(zip(
            wcs.wcs.ctype, wcs.wcs.crval, wcs.wcs.crpix, wcs.wcs.cdelt), start=1):
        hdu.header[f"TCTYP{axis}"] = ctype
        hdu.header[f"TCRVL{axis}"] = crval
        hdu.header[f"TCRPX{axis}"] = crpix
        hdu.header[f"TCDLT{axis}"] = cdelt
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
    return path


# ------------------------------------------------------------------
# Source selection
# ------------------------------------------------------------------

def test_select_point_source_above_floors():
    assert masking.select_sources(_sources(), "xmm").tolist() == [True]


def test_select_rejects_extended():
    # A fitted extent means real emission (e.g. a subcluster) — never mask
    assert masking.select_sources(_sources(extent_arcsec=13.8), "xmm").tolist() == [False]


def test_select_rejects_below_floors():
    assert masking.select_sources(_sources(det_stat=2.0), "xmm").tolist() == [False]
    assert masking.select_sources(_sources(flux=1e-16), "xmm").tolist() == [False]


def test_select_center_guard_protects_core():
    src = _sources(RA=154.281, Dec=59.5601)  # ~4" from the guard center
    selected = masking.select_sources(src, "xmm", guards=[(154.28, 59.56, 1.0)])
    assert selected.tolist() == [False]
    # Guard disabled -> maskable again
    selected = masking.select_sources(src, "xmm", guards=[(154.28, 59.56, 0.0)])
    assert selected.tolist() == [True]


def test_select_multiple_guards():
    # Two sources: one on a "BCG", one in open field
    src = pd.concat([_sources(RA=154.30, Dec=59.60),
                     _sources(RA=154.20, Dec=59.50)], ignore_index=True)
    guards = [(154.28, 59.56, 1.0),        # cluster center (protects neither)
              (154.30, 59.6002, 0.75)]     # BCG on the first source
    selected = masking.select_sources(src, "xmm", guards=guards)
    assert selected.tolist() == [False, True]


def test_select_use_column_vetoes_and_forces():
    vetoed = _sources()
    vetoed["use"] = 0
    assert masking.select_sources(vetoed, "xmm").tolist() == [False]

    forced = _sources(flux=1e-16)  # below the flux floor
    forced["use"] = 2
    assert masking.select_sources(forced, "xmm").tolist() == [True]


# ------------------------------------------------------------------
# Mask radii
# ------------------------------------------------------------------

def test_radii_offaxis_growth_chandra():
    near = _sources(RA=154.28, Dec=59.56, flux=0.0)
    far = _sources(RA=154.28, Dec=59.56 + 10 / 60.0, flux=0.0)  # 10' off-axis
    r_near = masking.source_mask_radii(near, "chandra", pointing=(154.28, 59.56))[0]
    r_far = masking.source_mask_radii(far, "chandra", pointing=(154.28, 59.56))[0]
    assert r_near == pytest.approx(8.0)
    assert r_far == pytest.approx(8.0 + 0.12 * 100.0, rel=1e-3)


def test_radii_flux_scaling_capped():
    modest = masking.source_mask_radii(_sources(flux=5e-14), "xmm")[0]
    bright = masking.source_mask_radii(_sources(flux=4 * 5e-14), "xmm")[0]
    blazing = masking.source_mask_radii(_sources(flux=1e-10), "xmm")[0]
    assert modest == pytest.approx(20.0)
    assert bright == pytest.approx(40.0)      # sqrt(4) = 2x
    assert blazing == pytest.approx(60.0)     # capped at 3x


# ------------------------------------------------------------------
# Circle mask geometry
# ------------------------------------------------------------------

def test_build_circle_mask_geometry():
    wcs = _make_wcs()  # 4"/pix, 64x64
    ra, dec = wcs.wcs_pix2world([32.0], [32.0], 0)
    mask = masking.build_circle_mask((64, 64), wcs, ra, dec, np.array([20.0]))

    assert mask[32, 32]                     # center masked
    assert not mask[32, 45]                 # 52" away: outside the 20" circle
    area = np.pi * (20.0 / 4.0) ** 2        # ~78.5 pixels
    assert 0.8 * area < mask.sum() < 1.25 * area


def test_build_circle_mask_empty_and_offimage():
    wcs = _make_wcs()
    assert not masking.build_circle_mask((64, 64), wcs, np.array([]), np.array([]),
                                         np.array([])).any()
    # A circle far off the image contributes nothing (bbox clipped away)
    mask = masking.build_circle_mask((64, 64), wcs, np.array([200.0]),
                                     np.array([-30.0]), np.array([20.0]))
    assert not mask.any()


# ------------------------------------------------------------------
# Footprints
# ------------------------------------------------------------------

def test_footprint_from_expmaps_union(tmp_path):
    # Complementary halves: union covers everything only where some camera looks
    left = _write_expmap(tmp_path / "m1.fits", (64, 64), np.s_[:, :30])
    right = _write_expmap(tmp_path / "pn.fits", (64, 64), np.s_[:, 34:])
    footprint = masking.footprint_from_expmaps([left, right], (64, 64), verbose=False)

    assert footprint[32, 10] and footprint[32, 50]
    assert not footprint[32, 32]            # the gap no camera covers


def test_footprint_from_expmaps_skips_mismatched(tmp_path):
    good = _write_expmap(tmp_path / "ok.fits", (64, 64), np.s_[:, :30])
    bad = _write_expmap(tmp_path / "bad.fits", (32, 32), np.s_[:, :10])
    footprint = masking.footprint_from_expmaps([good, bad], (64, 64), verbose=False)
    assert footprint is not None and footprint[32, 10] and not footprint[32, 50]

    assert masking.footprint_from_expmaps([bad], (64, 64), verbose=False) is None


def _write_expmap_inst(path, shape, value, instrume, gap_slice=None):
    data = np.full(shape, float(value))
    if gap_slice is not None:
        data[gap_slice] = 0.0
    header = _make_wcs(shape=shape).to_header()
    header["INSTRUME"] = instrume
    fits.writeto(path, data, header, overwrite=True)
    return path


def test_exposure_flat_weights_and_normalizes(tmp_path):
    # PN with a chip-gap column, both MOS cameras full: the flat must drop
    # in the gap by the PN sensitivity share, not the exposure share
    pn = _write_expmap_inst(tmp_path / "pn.fits", (64, 64), 100.0, "EPN",
                            gap_slice=np.s_[:, 30:34])
    m1 = _write_expmap_inst(tmp_path / "m1.fits", (64, 64), 100.0, "EMOS1")
    m2 = _write_expmap_inst(tmp_path / "m2.fits", (64, 64), 100.0, "EMOS2")

    flat, footprint = masking.exposure_flat_from_expmaps([pn, m1, m2], (64, 64),
                                                         verbose=False)
    assert footprint.all()                          # MOS covers the PN gap
    assert flat[32, 10] == pytest.approx(1.0)       # median-normalized
    # Gap: (0.4 + 0.4) / (1 + 0.4 + 0.4)
    assert flat[32, 32] == pytest.approx(0.8 / 1.8, rel=1e-3)


def test_flatten_exposure_splits_particles():
    # counts = sky*flat + particles: after correction the field is flat at
    # sky + particles, with no edge over-brightening
    flat = np.ones((80, 80))
    flat[:, :20] = 0.5                       # vignetted edge band
    footprint = np.ones((80, 80), dtype=bool)
    counts = 5.0 * flat + 2.0

    corrected, lowexp, particles = masking.flatten_exposure(counts, flat, footprint)
    assert particles == pytest.approx(2.0, rel=1e-6)
    assert corrected[40, 10] == pytest.approx(7.0, rel=1e-6)   # edge band
    assert corrected[40, 60] == pytest.approx(7.0, rel=1e-6)   # center
    assert not lowexp.any()

    # Pure division (particles=0) would over-brighten the edge band
    naive = counts / flat
    assert naive[40, 10] > 1.2 * naive[40, 60]


def test_footprint_from_fov_polygons(tmp_path):
    wcs = _make_wcs()
    # One square chip over image pixels ~[9..39] (1-based corners 10..40)
    fov = _write_fov(tmp_path / "fov1.fits", wcs,
                     [[(10, 10), (40, 10), (40, 40), (10, 40)]])
    footprint = masking.footprint_from_fov(fov, (64, 64), wcs)

    assert footprint is not None
    assert footprint[20, 20]
    assert not footprint[55, 55]


def test_footprint_from_fov_unparseable(tmp_path):
    bad = tmp_path / "not_fov.fits"
    fits.writeto(bad, np.ones((4, 4)))
    assert masking.footprint_from_fov(bad, (64, 64), _make_wcs()) is None


# ------------------------------------------------------------------
# Masked smoothing
# ------------------------------------------------------------------

def test_masked_smoothing_interpolates_hole():
    img = np.ones((64, 64))
    bad = np.zeros((64, 64), dtype=bool)
    bad[28:37, 28:37] = True

    plain = smoothing(np.where(bad, 0.0, img), 2.0, fill=False)
    masked = masking.masked_smoothing(img, 2.0, bad=bad)

    assert plain[32, 32] < 0.5              # the hole drags a plain smooth down
    assert masked[32, 32] == pytest.approx(1.0, rel=1e-6)


def test_masked_smoothing_footprint_zeroed_not_dragged():
    img = np.ones((64, 64))
    footprint = np.zeros((64, 64), dtype=bool)
    footprint[:, :32] = True

    out = masking.masked_smoothing(img, 2.0, footprint=footprint)
    assert (out[:, 32:] == 0).all()                         # off-detector: exact 0
    assert out[32, 30] == pytest.approx(1.0, rel=1e-6)      # edge not dimmed


def test_masked_smoothing_fills_hole_wider_than_kernel():
    # Real-world regime: 20" mask hole vs 8" FWHM kernel (sigma ~0.85 px)
    img = np.ones((64, 64))
    bad = np.zeros((64, 64), dtype=bool)
    yy, xx = np.mgrid[:64, :64]
    bad[(xx - 32) ** 2 + (yy - 32) ** 2 <= 8**2] = True

    out = masking.masked_smoothing(img, 0.85, bad=bad)
    assert out[32, 32] == pytest.approx(1.0, rel=1e-6)   # multi-scale fill
    assert out[32, 12] == pytest.approx(1.0, rel=1e-6)   # untouched field


def test_masked_smoothing_bridges_chip_gap():
    img = np.ones((64, 64))
    footprint = np.ones((64, 64), dtype=bool)
    footprint[:, 30:34] = False     # interior chip gap
    footprint[:, 56:] = False       # off-detector edge

    out = masking.masked_smoothing(img, 0.85, footprint=footprint)
    assert out[32, 32] == pytest.approx(1.0, rel=1e-6)   # gap interpolated
    assert (out[:, 56:] == 0).all()                       # exterior stays 0


def test_masked_smoothing_matches_plain_interior():
    rng = np.random.default_rng(7)
    img = rng.poisson(0.3, size=(64, 64)).astype(float)
    plain = smoothing(img, 2.0, fill=False)
    norm = masking.masked_smoothing(img, 2.0)
    assert np.allclose(norm[10:-10, 10:-10], plain[10:-10, 10:-10], rtol=1e-6)


def test_masked_smoothing_no_kernel_zeroes_masked():
    img = np.ones((8, 8))
    bad = np.zeros((8, 8), dtype=bool)
    bad[0, 0] = True
    out = masking.masked_smoothing(img, 0.0, bad=bad)
    assert out[0, 0] == 0.0 and out[4, 4] == 1.0


# ------------------------------------------------------------------
# OBSMLI parsing + CSV cache
# ------------------------------------------------------------------

def test_point_sources_from_obsmli(tmp_path):
    path = tmp_path / "obsmli.fits"
    hdu = fits.BinTableHDU.from_columns(fits.ColDefs([
        fits.Column(name="RA", format="D", array=np.array([154.30, 154.25])),
        fits.Column(name="DEC", format="D", array=np.array([59.60, 59.55])),
        fits.Column(name="EP_TOT_FLUX", format="E", array=np.array([1e-13, 2e-14])),
        fits.Column(name="EP_DET_ML", format="E", array=np.array([120.0, 15.0])),
        fits.Column(name="EP_EXTENT", format="E", array=np.array([0.0, 13.8])),
    ]), name="SRCLIST")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)

    sources = masking.point_sources_from_obsmli(path)
    assert list(sources.columns) == ["RA", "Dec", "flux", "det_stat", "extent_arcsec"]
    assert len(sources) == 2
    assert sources["extent_arcsec"].tolist() == pytest.approx([0.0, 13.8], rel=1e-5)


def test_sources_csv_roundtrip(tmp_path):
    path = tmp_path / "sources.csv"
    sources = pd.concat([_sources(), _sources(RA=154.25)], ignore_index=True)
    masking.save_sources_csv(path, sources, selected=np.array([True, False]))

    loaded = masking.load_sources_csv(path)
    assert loaded is not None
    assert loaded["use"].tolist() == [1, 0]

    assert masking.load_sources_csv(tmp_path / "absent.csv") is None
