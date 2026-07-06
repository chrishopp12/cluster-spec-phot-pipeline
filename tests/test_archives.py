"""Tests for xray/archives.py — archival X-ray retrieval and resolution.

All tests are offline (synthetic FITS + monkeypatched fetch) except the
live archive queries at the bottom, which are skipped unless
CLUSTER_PIPELINE_NETWORK_TESTS is set.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest
import yaml
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from cluster_pipeline.constants import (
    DEFAULT_CONTOUR_LEVELS,
    DEFAULT_PSF_ARCSEC,
    DEFAULT_XRAY_ARCHIVAL_CONTOUR_LEVELS,
    DEFAULT_XRAY_ARCHIVAL_PSF_ARCSEC,
    DEFAULT_XRAY_FILENAME,
)
from cluster_pipeline.models.cluster import Cluster
from cluster_pipeline.plotting.optical import _resolve_xray_contour_params
from cluster_pipeline.xray import archives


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


def _write_sparse_counts(path, shape=(64, 64), extra_dims=False, seed=42):
    """Synthetic Poisson-sparse counts image (~86% zeros), like archive products."""
    rng = np.random.default_rng(seed)
    data = rng.poisson(0.15, size=shape).astype(float)
    if extra_dims:
        data = data[None, ...]  # degenerate leading axis
    fits.writeto(path, data, _make_wcs(shape=shape).to_header(), overwrite=True)
    return path


def _make_cluster(tmp_path, **kwargs):
    kwargs.setdefault("identifier", "TESTX")
    cluster = Cluster(base_path=tmp_path, ra=154.28, dec=59.56, **kwargs)
    os.makedirs(cluster.xray_path, exist_ok=True)
    return cluster


def _boom(*args, **kwargs):
    raise AssertionError("fetch_archival_xray should not have been called")


# ------------------------------------------------------------------
# Image preparation
# ------------------------------------------------------------------

def test_prepare_archival_image_squeezes_smooths_stamps(tmp_path):
    raw = _write_sparse_counts(tmp_path / "raw.fits", extra_dims=True)
    out = archives.prepare_archival_image(
        raw, tmp_path / "prepared.fits", smooth_arcsec=8.0,
        provenance={"mission": "xmm", "obsid": "0406630201",
                    "source_url": "https://example/P0406630201.FTZ"},
        verbose=False,
    )

    with fits.open(out) as hdul:
        data = hdul[0].data
        header = hdul[0].header

    assert data.ndim == 2
    assert np.isfinite(data).all()

    # Smoothing must de-sparsify the Poisson zeros
    raw_data = np.squeeze(fits.getdata(raw))
    assert (data == 0).mean() < 0.5 * (raw_data == 0).mean()

    # Provenance stamps
    assert header["ARCHMISS"] == "XMM"
    assert header["ARCHOBS"] == "0406630201"
    assert header["ARCHSMTH"] == pytest.approx(8.0)
    assert "ARCHDATE" in header

    # Celestial WCS preserved (same pixel scale)
    wcs = WCS(header)
    assert wcs.has_celestial
    scale = np.abs(wcs.proj_plane_pixel_scales()[0].to_value("arcsec"))
    assert scale == pytest.approx(4.0, rel=1e-6)


def test_prepare_archival_image_smooth_zero_passthrough(tmp_path):
    raw = _write_sparse_counts(tmp_path / "raw.fits")
    out = archives.prepare_archival_image(raw, tmp_path / "prepared.fits",
                                          smooth_arcsec=0.0, verbose=False)
    raw_data = np.squeeze(fits.getdata(raw))
    assert np.allclose(fits.getdata(out), raw_data)


def test_prepare_archival_image_rejects_no_celestial_wcs(tmp_path):
    path = tmp_path / "nowcs.fits"
    fits.writeto(path, np.ones((8, 8)))
    with pytest.raises(ValueError, match="celestial WCS"):
        archives.prepare_archival_image(path, tmp_path / "out.fits", verbose=False)


def test_prepare_archival_image_rejects_non_2d(tmp_path):
    path = tmp_path / "cube.fits"
    fits.writeto(path, np.ones((3, 8, 8)), _make_wcs(shape=(8, 8)).to_header())
    with pytest.raises(ValueError, match="2D"):
        archives.prepare_archival_image(path, tmp_path / "out.fits", verbose=False)


# ------------------------------------------------------------------
# Manifest
# ------------------------------------------------------------------

def test_manifest_roundtrip(tmp_path):
    manifest = {"mission": "xmm", "obsid": "0406630201",
                "filename": "archival/xmm_0406630201_image.fits",
                "exposure_ks": 41.47}
    archives._write_manifest(tmp_path, manifest)
    assert archives.load_manifest(tmp_path) == manifest


def test_load_manifest_missing(tmp_path):
    assert archives.load_manifest(tmp_path) is None


def test_load_manifest_not_a_dict(tmp_path):
    path = archives.manifest_path(tmp_path)
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("- just\n- a list\n")
    assert archives.load_manifest(tmp_path) is None


# ------------------------------------------------------------------
# Resolver precedence
# ------------------------------------------------------------------

def test_resolver_prefers_official(tmp_path, monkeypatch):
    cluster = _make_cluster(tmp_path)
    fits.writeto(cluster.xray_file, np.ones((4, 4)))
    # A cached archival product must NOT shadow the official file
    archives._write_manifest(cluster.xray_path,
                             {"mission": "xmm", "obsid": "1",
                              "filename": "archival/xmm_1_image.fits"})
    monkeypatch.setattr(archives, "fetch_archival_xray", _boom)

    resolved = archives.resolve_xray_file(cluster, fetch=True, verbose=False)
    assert resolved == cluster.xray_file
    assert cluster.xray_filename == DEFAULT_XRAY_FILENAME


def test_resolver_uses_cached_archival(tmp_path, monkeypatch):
    cluster = _make_cluster(tmp_path)
    arch_dir = os.path.join(cluster.xray_path, "archival")
    os.makedirs(arch_dir)
    fits.writeto(os.path.join(arch_dir, "xmm_1_image.fits"), np.ones((4, 4)))
    archives._write_manifest(cluster.xray_path,
                             {"mission": "xmm", "obsid": "1",
                              "filename": "archival/xmm_1_image.fits",
                              "exposure_ks": 10.0,
                              "prep": archives._prep_params(cluster)})
    monkeypatch.setattr(archives, "fetch_archival_xray", _boom)

    resolved = archives.resolve_xray_file(cluster, fetch=True, verbose=False)
    assert resolved is not None and os.path.isfile(resolved)
    # In-memory redirect: downstream cluster.xray_file consumers now see it
    assert cluster.xray_filename == "archival/xmm_1_image.fits"
    assert cluster.xray_file == resolved


def test_resolver_none_without_fetch(tmp_path, monkeypatch):
    cluster = _make_cluster(tmp_path)
    monkeypatch.setattr(archives, "fetch_archival_xray", _boom)
    assert archives.resolve_xray_file(cluster, fetch=False, verbose=False) is None


def test_resolver_respects_archival_off(tmp_path, monkeypatch):
    cluster = _make_cluster(tmp_path, xray_archival=False)
    monkeypatch.setattr(archives, "fetch_archival_xray", _boom)
    assert archives.resolve_xray_file(cluster, fetch=True, verbose=False) is None


def test_resolver_fetch_success(tmp_path, monkeypatch):
    cluster = _make_cluster(tmp_path)

    def fake_fetch(ra, dec, xray_path, **kwargs):
        filename = "archival/chandra_20566_image.fits"
        full = os.path.join(str(xray_path), filename)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        fits.writeto(full, np.ones((4, 4)))
        return {"mission": "chandra", "obsid": "20566", "filename": filename}

    monkeypatch.setattr(archives, "fetch_archival_xray", fake_fetch)
    resolved = archives.resolve_xray_file(cluster, fetch=True, verbose=False)
    assert resolved is not None and os.path.isfile(resolved)
    assert cluster.xray_filename == "archival/chandra_20566_image.fits"


# ------------------------------------------------------------------
# Candidate filtering / ranking
# ------------------------------------------------------------------

def test_chandra_candidate_filtering():
    table = Table({
        "ObsId": [1, 1, 2, 3, 4],
        "target_name": ["A", "A", "B", "C", "D"],
        "obs_date": ["2018-01-01"] * 5,
        "RA": [154.28, 154.28, 154.30, 154.28, 160.0],
        "Dec": [59.56] * 5,
        "Instrument": ["ACIS-I", "ACIS-I", "HRC-I", "ACIS-S", "ACIS-I"],
        "Exposure": [15.0, 15.0, 50.0, 40.0, 99.0],
        "Grating": ["NONE", "NONE", "NONE", "HETG", "NONE"],
    })
    candidates = archives._chandra_candidates_from_table(table, 154.28, 59.56,
                                                         radius_arcmin=15.0)
    # ObsID 1 deduplicated; 2 dropped (HRC); 3 dropped (grating); 4 dropped (far)
    assert [c["obsid"] for c in candidates] == ["1"]
    assert candidates[0]["instrument"] == "ACIS-I"
    assert candidates[0]["sep_arcmin"] == pytest.approx(0.0, abs=0.01)


def test_chandra_candidates_ranked_by_exposure():
    table = Table({
        "ObsId": [10, 11],
        "target_name": ["A", "A"],
        "obs_date": ["2018-01-01"] * 2,
        "RA": [154.28, 154.30],
        "Dec": [59.56, 59.56],
        "Instrument": ["ACIS-I", "ACIS-I"],
        "Exposure": [15.0, 40.0],
        "Grating": ["NONE", "NONE"],
    })
    candidates = archives._chandra_candidates_from_table(table, 154.28, 59.56,
                                                         radius_arcmin=15.0)
    assert [c["obsid"] for c in candidates] == ["11", "10"]


def test_xmm_candidate_filtering():
    table = Table({
        "obsid": ["0406630201", "0406630501", "0999999999"],
        "status": ["archived", "archived", "scheduled"],
        "name": ["A959", "A959", "X"],
        "ra": [154.4041665] * 3,
        "dec": [59.5625] * 3,
        "time": [54000.0] * 3,
        "duration": [41473, 7028, 99999],
    })
    candidates = archives._xmm_candidates_from_table(table, 154.28, 59.56)
    # "scheduled" dropped; remainder sorted by duration
    assert [c["obsid"] for c in candidates] == ["0406630201", "0406630501"]
    assert candidates[0]["exposure_ks"] == pytest.approx(41.47, abs=0.01)


# ------------------------------------------------------------------
# Cluster / config plumbing
# ------------------------------------------------------------------

def test_xray_filename_configurable(tmp_path):
    cluster = Cluster(identifier="T", base_path=tmp_path,
                      xray_filename="archival/xmm_1_image.fits")
    assert cluster.xray_file.endswith(os.path.join("Xray", "archival", "xmm_1_image.fits"))

    default_cluster = Cluster(identifier="T", base_path=tmp_path)
    assert default_cluster.xray_file.endswith(DEFAULT_XRAY_FILENAME)


def test_init_cluster_flattens_xray_block(tmp_path):
    cluster_dir = tmp_path / "TESTY"
    cluster_dir.mkdir()
    cfg = {
        "identifier": "TESTY", "ra": 10.0, "dec": 20.0, "redshift": 0.3,
        "xray": {
            "filename": "archival/xmm_1_image.fits",
            "archival": False,
            "archival_priority": ["chandra", "xmm"],
            "archival_smooth": 4.0,
        },
    }
    with open(cluster_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    from cluster_pipeline.models.init_cluster import cluster_init
    cluster = cluster_init("TESTY", base_path=tmp_path, verbose=False)

    assert cluster.xray_filename == "archival/xmm_1_image.fits"
    assert cluster.xray_archival is False
    assert cluster.xray_archival_priority == ("chandra", "xmm")
    assert cluster.xray_archival_smooth == pytest.approx(4.0)


# ------------------------------------------------------------------
# Archival-aware contour parameter resolution
# ------------------------------------------------------------------

def _header(mission=None):
    header = fits.Header()
    if mission:
        header["ARCHMISS"] = mission
    return header


def _default_cluster_params():
    return SimpleNamespace(contour_levels=DEFAULT_CONTOUR_LEVELS, psf=DEFAULT_PSF_ARCSEC)


def test_contour_params_official_image_unchanged():
    levels, psf = _resolve_xray_contour_params(None, None, _default_cluster_params(), _header())
    assert levels == tuple(DEFAULT_CONTOUR_LEVELS)
    assert psf == DEFAULT_PSF_ARCSEC


def test_contour_params_archival_mission_defaults():
    for mission in ("XMM", "CHANDRA"):
        levels, psf = _resolve_xray_contour_params(None, None, _default_cluster_params(),
                                                   _header(mission))
        assert levels == DEFAULT_XRAY_ARCHIVAL_CONTOUR_LEVELS[mission]
        assert psf == DEFAULT_XRAY_ARCHIVAL_PSF_ARCSEC[mission]


def test_contour_params_tuned_cluster_beats_archival():
    tuned = SimpleNamespace(contour_levels=(2.0, 0.0, 8), psf=12.0)
    levels, psf = _resolve_xray_contour_params(None, None, tuned, _header("XMM"))
    assert levels == (2.0, 0.0, 8)
    assert psf == 12.0


def test_contour_params_user_override_beats_everything():
    tuned = SimpleNamespace(contour_levels=(2.0, 0.0, 8), psf=12.0)
    levels, psf = _resolve_xray_contour_params((7.0, 0.0, 5), 20.0, tuned, _header("XMM"))
    assert levels == (7.0, 0.0, 5)
    assert psf == 20.0


def test_contour_params_no_cluster():
    levels, psf = _resolve_xray_contour_params(None, None, None, _header("CHANDRA"))
    assert levels == DEFAULT_XRAY_ARCHIVAL_CONTOUR_LEVELS["CHANDRA"]
    assert psf == DEFAULT_XRAY_ARCHIVAL_PSF_ARCSEC["CHANDRA"]

    levels, psf = _resolve_xray_contour_params(None, None, None, _header())
    assert levels == tuple(DEFAULT_CONTOUR_LEVELS)
    assert psf == DEFAULT_PSF_ARCSEC


def test_contour_params_unknown_mission_falls_back():
    levels, psf = _resolve_xray_contour_params(None, None, _default_cluster_params(),
                                               _header("ROSAT"))
    assert levels == tuple(DEFAULT_CONTOUR_LEVELS)
    assert psf == DEFAULT_PSF_ARCSEC


def _flat_bg_image(shape=(64, 64), bg=10.0, hot=50.0):
    """Flat-ish interior background, near-zero exterior frame, one hot spot.

    The 1e-6 exterior mimics a smoothed archival image, where convolution
    bleeds tiny positives into the zeroed off-detector region and pins the
    1st percentile of "valid" pixels to ~0.
    """
    data = np.full(shape, 1e-6)
    yy, xx = np.indices(shape)
    data[8:-8, 8:-8] = bg + 0.5 * (-1.0) ** (yy + xx)[8:-8, 8:-8]
    data[30:34, 30:34] = hot
    return data


def test_define_contours_anchor_median_vs_p1():
    from cluster_pipeline.plotting.optical import define_contours_fov

    wcs = _make_wcs()
    data = _flat_bg_image()
    optical = np.ones_like(data)

    valid = np.isfinite(data) & (data > 0)
    med = np.median(data[valid])
    std = 1.4826 * np.median(np.abs(data[valid] - med))
    p1 = np.percentile(data[valid], 1.0)

    lv_p1 = define_contours_fov(data, optical, wcs, wcs, (3.5, 0.0, 5), anchor="p1")
    lv_med = define_contours_fov(data, optical, wcs, wcs, (3.5, 0.0, 5), anchor="median")

    assert lv_p1[0] == pytest.approx(p1 + 3.5 * std)
    assert lv_med[0] == pytest.approx(med + 3.5 * std)
    assert lv_med[0] > lv_p1[0]
    # Ceiling (max in FoV) is anchor-independent
    assert lv_med[-1] == pytest.approx(lv_p1[-1])

    with pytest.raises(ValueError, match="anchor"):
        define_contours_fov(data, optical, wcs, wcs, (3.5, 0.0, 5), anchor="mean")


def test_define_contours_stat_mask_restricts_floor_stats():
    from cluster_pipeline.plotting.optical import define_contours_fov

    wcs = _make_wcs()
    data = _flat_bg_image()
    optical = np.ones_like(data)

    interior = np.zeros(data.shape, dtype=bool)
    interior[8:-8, 8:-8] = True

    zi = data[interior]
    med = np.median(zi)
    std = 1.4826 * np.median(np.abs(zi - med))

    lv = define_contours_fov(data, optical, wcs, wcs, (3.5, 0.0, 5),
                             anchor="median", stat_mask=interior)
    lv_mix = define_contours_fov(data, optical, wcs, wcs, (3.5, 0.0, 5),
                                 anchor="median")

    assert lv[0] == pytest.approx(med + 3.5 * std)
    # Mixture stats include the near-zero exterior: lower median, inflated sigma
    assert lv[0] != pytest.approx(lv_mix[0])
    # Ceiling still comes from the full FoV (hot spot outside nothing)
    assert lv[-1] == pytest.approx(lv_mix[-1])


def test_add_xray_contours_median_anchor_keys_off_archmiss(tmp_path):
    import matplotlib.pyplot as plt
    from cluster_pipeline.plotting.optical import add_xray_contours

    wcs = _make_wcs()
    data = _flat_bg_image()
    official = tmp_path / "official.fits"
    archival = tmp_path / "archival.fits"
    fits.writeto(official, data, wcs.to_header())
    header = wcs.to_header()
    header["ARCHMISS"] = "XMM"
    fits.writeto(archival, data, header)

    optical = np.ones_like(data)
    floors = {}
    for path in (official, archival):
        fig, ax = plt.subplots(subplot_kw={"projection": wcs})
        artist = add_xray_contours(ax, str(path), optical, wcs,
                                   xray_levels=(3.5, 0.0, 5), xray_psf=8.0)
        floors[path.name] = min(artist.levels)
        plt.close(fig)

    # Same explicit levels/psf for both: only the anchor differs (p1 vs median)
    assert floors["archival.fits"] > floors["official.fits"]


def test_add_xray_contours_interior_stats_key_off_archexpc(tmp_path):
    import matplotlib.pyplot as plt
    from cluster_pipeline.plotting.optical import add_xray_contours

    wcs = _make_wcs()
    # Exact-zero exterior (like a prepared archival image) dominating the
    # frame, so mixture and interior-only floor statistics clearly separate.
    data = np.zeros((64, 64))
    yy, xx = np.indices(data.shape)
    data[20:-20, 20:-20] = 10.0 + 0.5 * (-1.0) ** (yy + xx)[20:-20, 20:-20]
    data[30:34, 30:34] = 50.0

    floors = {}
    for name, flattened in (("plain.fits", False), ("flat.fits", True)):
        header = wcs.to_header()
        header["ARCHMISS"] = "XMM"
        if flattened:
            header["ARCHEXPC"] = True
        fits.writeto(tmp_path / name, data, header)
        fig, ax = plt.subplots(subplot_kw={"projection": wcs})
        artist = add_xray_contours(ax, str(tmp_path / name), np.ones_like(data), wcs,
                                   xray_levels=(3.5, 0.0, 5), xray_psf=8.0)
        floors[name] = min(artist.levels)
        plt.close(fig)

    # Flattened image floors from interior-only stats (median ~10), the
    # unflattened one from the mixture (median in the near-zero bleed)
    assert floors["flat.fits"] != pytest.approx(floors["plain.fits"])
    assert floors["flat.fits"] > 10.0


# ------------------------------------------------------------------
# Masked preparation + re-prep
# ------------------------------------------------------------------

def _write_counts_with_blob(path, shape=(64, 64), blob_px=(20, 44), blob_counts=200.0):
    """Sparse counts image with a bright point source at ``blob_px`` (y, x)."""
    rng = np.random.default_rng(3)
    data = rng.poisson(0.15, size=shape).astype(float)
    data[blob_px] += blob_counts
    wcs = _make_wcs(shape=shape)
    fits.writeto(path, data, wcs.to_header(), overwrite=True)
    ra, dec = wcs.wcs_pix2world([blob_px[1]], [blob_px[0]], 0)
    return path, float(ra[0]), float(dec[0])


def test_prepare_masks_point_source(tmp_path):
    raw, ra, dec = _write_counts_with_blob(tmp_path / "raw.fits")

    unmasked = archives.prepare_archival_image(
        raw, tmp_path / "unmasked.fits", smooth_arcsec=8.0, verbose=False)
    masked = archives.prepare_archival_image(
        raw, tmp_path / "masked.fits", smooth_arcsec=8.0,
        mask_circles=[(ra, dec, 20.0)], verbose=False)

    with fits.open(unmasked) as hdul:
        peak_unmasked = hdul[0].data[20, 44]
    with fits.open(masked) as hdul:
        peak_masked = hdul[0].data[20, 44]
        header = hdul[0].header

    assert peak_masked < 0.05 * peak_unmasked   # AGN interpolated away
    assert header["ARCHNSRC"] == 1
    assert header["ARCHFPT"] == "none"


def test_prepare_applies_expmap_footprint(tmp_path):
    raw, _, _ = _write_counts_with_blob(tmp_path / "raw.fits")
    expmap = tmp_path / "expmap.fits"
    exp = np.zeros((64, 64))
    exp[:, :48] = 100.0
    fits.writeto(expmap, exp, _make_wcs().to_header(), overwrite=True)

    out = archives.prepare_archival_image(
        raw, tmp_path / "prepared.fits", smooth_arcsec=8.0,
        footprint_files={"expmaps": [expmap]}, verbose=False)

    with fits.open(out) as hdul:
        data = hdul[0].data
        header = hdul[0].header
    assert (data[:, 48:] == 0).all()
    assert header["ARCHFPT"] == "expmaps"
    assert header["ARCHEXPC"] is True


def test_prepare_flat_removes_stripe(tmp_path):
    # Counts deficit exactly tracking the sensitivity-weighted exposure:
    # after the flat-field the stripe must vanish. (A MOS gap keeps the
    # relative exposure above the interpolation floor; deeper deficits
    # like single-camera rims are interpolated instead of divided.)
    header = _make_wcs().to_header()
    pn_header = header.copy()
    pn_header["INSTRUME"] = "EPN"
    fits.writeto(tmp_path / "pn_exp.fits", np.full((64, 64), 100.0), pn_header,
                 overwrite=True)
    m1_header = header.copy()
    m1_header["INSTRUME"] = "EMOS1"
    exp = np.full((64, 64), 100.0)
    exp[:, 30:34] = 0.0
    fits.writeto(tmp_path / "m1_exp.fits", exp, m1_header, overwrite=True)

    counts = np.full((64, 64), 10.0)
    counts[:, 30:34] *= 1.0 / 1.4          # PN-only share in the MOS gap
    fits.writeto(tmp_path / "raw.fits", counts, header, overwrite=True)

    out = archives.prepare_archival_image(
        tmp_path / "raw.fits", tmp_path / "prepared.fits", smooth_arcsec=0.0,
        footprint_files={"expmaps": [tmp_path / "pn_exp.fits",
                                     tmp_path / "m1_exp.fits"]},
        verbose=False)

    data = fits.getdata(out)
    assert data[32, 32] == pytest.approx(data[32, 10], rel=1e-3)  # stripe gone


def test_prep_signature_staleness(tmp_path):
    cluster = _make_cluster(tmp_path)
    params = archives._prep_params(cluster)
    manifest = {"filename": "archival/x.fits", "prep": dict(params)}
    assert archives._prep_is_current(manifest, params, cluster.xray_path)

    cluster.xray_archival_smooth = 12.0
    assert not archives._prep_is_current(manifest, archives._prep_params(cluster),
                                         cluster.xray_path)

    # Pre-masking manifests (no prep block) are always stale
    assert not archives._prep_is_current({"filename": "archival/x.fits"},
                                         params, cluster.xray_path)


def test_prep_signature_csv_edit(tmp_path):
    import time
    cluster = _make_cluster(tmp_path)
    arch_dir = os.path.join(cluster.xray_path, "archival")
    os.makedirs(arch_dir)
    img = os.path.join(arch_dir, "xmm_1_image.fits")
    csv = os.path.join(arch_dir, "sources_xmm_1.csv")
    fits.writeto(img, np.ones((4, 4)))
    params = archives._prep_params(cluster)
    manifest = {"filename": "archival/xmm_1_image.fits",
                "sources_csv": "archival/sources_xmm_1.csv",
                "prep": dict(params)}

    with open(csv, "w") as f:
        f.write("RA,Dec,flux,det_stat,extent_arcsec,use\n")
    os.utime(csv, (time.time() - 100, time.time() - 100))
    assert archives._prep_is_current(manifest, params, cluster.xray_path)

    os.utime(csv, None)  # user edit: CSV newer than the prepared image
    assert not archives._prep_is_current(manifest, params, cluster.xray_path)


def test_resolver_repreps_on_param_change(tmp_path, monkeypatch):
    cluster = _make_cluster(tmp_path)
    arch_dir = os.path.join(cluster.xray_path, "archival")
    raw_dir = os.path.join(arch_dir, "raw")
    os.makedirs(raw_dir)
    _write_sparse_counts(os.path.join(raw_dir, "raw.fits"))

    # Cached prep made with the default settings
    archives.prepare_archival_image(
        os.path.join(raw_dir, "raw.fits"),
        os.path.join(arch_dir, "xmm_1_image.fits"),
        smooth_arcsec=8.0, verbose=False)
    params = archives._prep_params(cluster)
    archives._write_manifest(cluster.xray_path, {
        "mission": "xmm", "obsid": "1",
        "filename": "archival/xmm_1_image.fits",
        "raw_file": "archival/raw/raw.fits",
        "prep": dict(params),
    })
    monkeypatch.setattr(archives, "fetch_archival_xray", _boom)
    monkeypatch.setattr(archives, "download_xmm_aux", lambda *a, **k: {})

    # Same settings: no re-prep
    resolved = archives.resolve_xray_file(cluster, fetch=True, verbose=False)
    assert resolved is not None
    with fits.open(resolved) as hdul:
        assert hdul[0].header["ARCHSMTH"] == 8.0

    # Changed smoothing: re-prepared from the cached raw, manifest updated
    cluster.xray_archival_smooth = 16.0
    resolved = archives.resolve_xray_file(cluster, fetch=True, verbose=False)
    with fits.open(resolved) as hdul:
        assert hdul[0].header["ARCHSMTH"] == 16.0
    manifest = archives.load_manifest(cluster.xray_path)
    assert manifest["prep"]["smooth_arcsec"] == 16.0

    # No fetch: stale cache is used as-is (plotting paths never re-prep)
    cluster.xray_archival_smooth = 4.0
    resolved = archives.resolve_xray_file(cluster, fetch=False, verbose=False)
    with fits.open(resolved) as hdul:
        assert hdul[0].header["ARCHSMTH"] == 16.0


def test_resolver_passes_mask_params_to_fetch(tmp_path, monkeypatch):
    cluster = _make_cluster(tmp_path, xray_mask_sources=False,
                            xray_mask_center_guard=2.5,
                            xray_mask_regions=((10.0, -5.0, 30.0),))
    captured = {}

    def fake_fetch(ra, dec, xray_path, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(archives, "fetch_archival_xray", fake_fetch)
    archives.resolve_xray_file(cluster, fetch=True, verbose=False)
    assert captured["mask_sources"] is False
    assert captured["mask_center_guard"] == 2.5
    assert captured["mask_regions"] == [[10.0, -5.0, 30.0]]
    assert captured["guard_positions"] == []  # no BCGs.csv for this cluster
    assert captured["band"] == "soft"


# ------------------------------------------------------------------
# XMM soft-band retrieval
# ------------------------------------------------------------------

def test_sum_band_images(tmp_path):
    header = _make_wcs(shape=(16, 16)).to_header()
    for name, value in (("b2.fits", 1.0), ("b3.fits", 2.0)):
        fits.writeto(tmp_path / name, np.full((16, 16), value), header)
    fits.writeto(tmp_path / "odd.fits", np.ones((8, 8)), header)  # shape mismatch

    out = archives._sum_band_images(
        [tmp_path / "b2.fits", tmp_path / "b3.fits", tmp_path / "odd.fits"],
        tmp_path / "sum.fits", verbose=False)
    assert out is not None
    data, hdr = fits.getdata(out), fits.getheader(out)
    assert np.allclose(data, 3.0)  # mismatched file skipped
    assert any("co-add" in str(card).lower() for card in hdr["HISTORY"])

    assert archives._sum_band_images([tmp_path / "missing.fits"],
                                     tmp_path / "nope.fits", verbose=False) is None


def _one_candidate(ra, dec, radius_arcmin=15.0):
    return [{"obsid": "0761590101", "target": "TEST", "exposure_ks": 23.0,
             "instrument": "EPIC", "obs_date": "", "sep_arcmin": 0.5}]


def _write_expmap(path, shape=(64, 64)):
    header = _make_wcs(shape=shape).to_header()
    header["INSTRUME"] = "EPN"
    fits.writeto(path, np.full(shape, 100.0), header)
    return path


def test_fetch_prefers_soft_band(tmp_path, monkeypatch):
    xray_path = tmp_path / "Xray"

    def fake_soft(obsid, dest_dir, **kwargs):
        summed = _write_sparse_counts(Path(dest_dir) / f"P{obsid}EPX000SOFT2300.fits")
        expmap = _write_expmap(Path(dest_dir) / f"P{obsid}PNU002EXPMAP2000.FTZ")
        return summed, "http://example/PPS/", [expmap]

    def fake_aux(obsid, dest_dir, include_expmaps=True, **kwargs):
        assert include_expmaps is False  # band expmaps already in hand
        return {}

    monkeypatch.setitem(archives._FINDERS, "xmm", _one_candidate)
    monkeypatch.setitem(archives._DOWNLOADERS, "xmm", _boom)
    monkeypatch.setattr(archives, "download_xmm_soft_image", fake_soft)
    monkeypatch.setattr(archives, "download_xmm_aux", fake_aux)

    manifest = archives.fetch_archival_xray(154.28, 59.56, xray_path,
                                            priority=("xmm",), band="soft",
                                            verbose=False)
    assert manifest is not None
    assert manifest["band"] == "soft"
    assert manifest["prep"]["band"] == "soft"
    prepared = os.path.join(str(xray_path), manifest["filename"])
    header = fits.getheader(prepared)
    assert header["ARCHBAND"] == "soft"
    assert header["ARCHFPT"] == "expmaps"


def test_fetch_soft_falls_back_to_full(tmp_path, monkeypatch):
    cluster = _make_cluster(tmp_path)

    def fake_full(obsid, dest_dir, **kwargs):
        raw = _write_sparse_counts(Path(dest_dir) / f"P{obsid}EPX000OIMAGE8000.FTZ")
        return raw, "http://example/full"

    monkeypatch.setitem(archives._FINDERS, "xmm", _one_candidate)
    monkeypatch.setitem(archives._DOWNLOADERS, "xmm", fake_full)
    monkeypatch.setattr(archives, "download_xmm_soft_image", lambda *a, **k: None)
    monkeypatch.setattr(archives, "download_xmm_aux",
                        lambda *a, **k: {})

    manifest = archives.fetch_archival_xray(154.28, 59.56, cluster.xray_path,
                                            priority=("xmm",), band="soft",
                                            verbose=False)
    assert manifest is not None
    assert manifest["band"] == "full"          # what the archive had
    assert manifest["prep"]["band"] == "soft"  # what was asked for

    # No thrash: the request matches the prep record, so the next resolve
    # uses the cache instead of re-fetching the missing band forever.
    monkeypatch.setattr(archives, "fetch_archival_xray", _boom)
    resolved = archives.resolve_xray_file(cluster, fetch=True, verbose=False)
    assert resolved is not None and resolved.endswith(manifest["filename"])


def test_resolver_refetches_on_band_change(tmp_path, monkeypatch):
    cluster = _make_cluster(tmp_path)
    arch_dir = os.path.join(cluster.xray_path, "archival")
    os.makedirs(arch_dir)
    fits.writeto(os.path.join(arch_dir, "xmm_1_image.fits"), np.ones((4, 4)))
    prep = archives._prep_params(cluster)
    prep["band"] = "full"  # cache was built as full band; cluster wants soft
    archives._write_manifest(cluster.xray_path,
                             {"mission": "xmm", "obsid": "1",
                              "filename": "archival/xmm_1_image.fits",
                              "band": "full", "prep": prep})

    calls = {}

    def fake_fetch(ra, dec, xray_path, **kwargs):
        calls["band"] = kwargs.get("band")
        filename = "archival/xmm_1_image.fits"
        return {"mission": "xmm", "obsid": "1", "filename": filename,
                "band": "soft", "prep": archives._prep_params(cluster)}

    monkeypatch.setattr(archives, "fetch_archival_xray", fake_fetch)
    resolved = archives.resolve_xray_file(cluster, fetch=True, verbose=False)
    assert calls["band"] == "soft"
    assert resolved is not None

    # Without fetch, the stale-band cache is still served (plotting path)
    cluster2 = _make_cluster(tmp_path, identifier="TESTX2")
    os.makedirs(os.path.join(cluster2.xray_path, "archival"), exist_ok=True)
    fits.writeto(os.path.join(cluster2.xray_path, "archival", "xmm_1_image.fits"),
                 np.ones((4, 4)))
    archives._write_manifest(cluster2.xray_path,
                             {"mission": "xmm", "obsid": "1",
                              "filename": "archival/xmm_1_image.fits",
                              "band": "full", "prep": prep})
    monkeypatch.setattr(archives, "fetch_archival_xray", _boom)
    assert archives.resolve_xray_file(cluster2, fetch=False, verbose=False) is not None


def test_bcg_guards_read_catalog(tmp_path):
    cluster = _make_cluster(tmp_path)
    assert archives._bcg_guards(cluster) == []

    with open(cluster.bcg_file, "w") as f:
        f.write("RA,Dec,z\n154.30,59.60,0.2\n154.25,,0.21\n")
    guards = archives._bcg_guards(cluster)
    assert len(guards) == 1                    # NaN Dec row dropped
    assert guards[0][:2] == (154.30, 59.60)
    assert guards[0][2] > 0


# ------------------------------------------------------------------
# Live archive queries (opt-in: CLUSTER_PIPELINE_NETWORK_TESTS=1)
# ------------------------------------------------------------------

requires_network = pytest.mark.skipif(
    not os.environ.get("CLUSTER_PIPELINE_NETWORK_TESTS"),
    reason="live archive queries; set CLUSTER_PIPELINE_NETWORK_TESTS=1 to run",
)


@requires_network
def test_live_chandra_search():
    candidates = archives.find_chandra_observations(217.2041727, 57.0665391)
    assert candidates
    assert all(c["mission"] == "chandra" for c in candidates)


@requires_network
def test_live_xmm_search():
    candidates = archives.find_xmm_observations(154.28, 59.56)
    assert any(c["obsid"] == "0406630201" for c in candidates)
