"""Tests for the Anderson-Darling normality computation and the clipped dispersions.

Exercises the deterministic Monte-Carlo AD p-value path (scipy goodness_of_fit)
directly — the integration fixture is too sparse (N<3 components) to reach it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from cluster_pipeline.config import save_config
from cluster_pipeline.models.cluster import Cluster
from cluster_pipeline.models.init_cluster import cluster_init
from cluster_pipeline.subclusters.statistics import (
    gapper_scale,
    make_stats_table,
    robust_dispersion,
    velocity_dispersion,
)

if TYPE_CHECKING:
    from pathlib import Path


def _fit_covering(z):
    """A single Gaussian fit (z_low, z_high, mean, std, weight) covering all of z."""
    return [(float(z.min()) - 0.01, float(z.max()) + 0.01,
             float(np.mean(z)), float(np.std(z, ddof=1)), 1.0)]


def test_ad_schema_and_determinism():
    """AD p-value is finite, reproducible, and uses the new single-method schema."""
    z = np.random.default_rng(0).normal(0.41, 0.005, 40)
    fits = _fit_covering(z)

    t1, _ = make_stats_table(z, fits, make_plots=False, verbose=False)
    t2, _ = make_stats_table(z, fits, make_plots=False, verbose=False)

    # New single-method schema (old dual-p-value columns are gone)
    assert "AD p-value" in t1.colnames
    assert "Normality" in t1.colnames
    assert "AD p-value (interpolated)" not in t1.colnames
    assert "Anderson Level" not in t1.colnames

    # The Monte-Carlo path actually ran (finite p-value for N >= 3)
    ad_p = float(t1["AD p-value"][0])
    assert np.isfinite(ad_p)
    assert 0.0 <= ad_p <= 1.0

    # Seeded => identical across calls
    assert float(t2["AD p-value"][0]) == ad_p


def test_ad_verdict_label():
    """The Normality verdict is one of the p-value-derived labels."""
    z = np.random.default_rng(1).normal(0.41, 0.005, 30)
    t, _ = make_stats_table(z, _fit_covering(z), make_plots=False, verbose=False)
    assert t["Normality"][0] in ("Reject normality", "Consistent with normal")


def test_ad_degenerate_is_nan():
    """A zero-variance component yields NaN (guarded, no crash, no divide warning)."""
    z = np.full(5, 0.41)
    t, _ = make_stats_table(z, _fit_covering(z), make_plots=False, verbose=False)
    assert not np.isfinite(float(t["AD p-value"][0]))
    assert t["Normality"][0] == "Insufficient data"


# ------------------------------------
# Clipped dispersions with bootstrap errors
# ------------------------------------

def _member_redshifts(n_members: int, sigma_v: float, z_mean: float = 0.44, seed: int = 0) -> np.ndarray:
    """Draw Gaussian member redshifts with a rest-frame dispersion in km/s."""
    velocities = np.random.default_rng(seed).normal(0, sigma_v, n_members)
    return z_mean + velocities / 299792.458 * (1 + z_mean)


def test_robust_dispersion_clips_interlopers() -> None:
    """Interlopers far outside the members are clipped and the input dispersion is recovered."""
    members = _member_redshifts(80, 1000)
    interlopers = _member_redshifts(4, 100, z_mean=0.475, seed=1)
    kinematics = robust_dispersion(np.concatenate([members, interlopers]), n_bootstrap=200)

    assert kinematics["n_spec"] == 84
    assert kinematics["n_used"] <= 80
    assert kinematics["estimator"] == "biweight"
    assert abs(kinematics["sigma_v"] - 1000) < 3 * kinematics["sigma_v_err"]
    assert kinematics["sigma_v_16"] < kinematics["sigma_v_84"]


def test_robust_dispersion_matches_pipeline_without_clipping() -> None:
    """With nothing to clip, the estimate equals the pipeline's biweight dispersion."""
    redshifts = _member_redshifts(40, 700)
    kinematics = robust_dispersion(redshifts, clip_sigma=10, n_bootstrap=50)
    z_mean, sigma_v, _ = velocity_dispersion(redshifts)
    assert np.isclose(kinematics["z_mean"], z_mean)
    assert np.isclose(kinematics["sigma_v"], sigma_v)


def test_robust_dispersion_small_samples() -> None:
    """Small samples use the gapper, and very small ones report no dispersion."""
    assert robust_dispersion(_member_redshifts(10, 600), n_bootstrap=50)["estimator"] == "gapper"

    pair = robust_dispersion(np.array([0.4348, 0.4330]))
    assert pair["estimator"] == "none"
    assert np.isclose(pair["z_mean"], 0.4339)
    assert np.isnan(pair["sigma_v"])


def test_robust_dispersion_is_reproducible() -> None:
    """The seeded bootstrap returns identical errors on repeated calls."""
    redshifts = _member_redshifts(30, 800)
    assert robust_dispersion(redshifts, n_bootstrap=100) == robust_dispersion(redshifts, n_bootstrap=100)


def test_gapper_scale_matches_gaussian_sigma() -> None:
    """The gapper returns the standard deviation of a large Gaussian sample."""
    values = np.random.default_rng(2).normal(0, 5, 5000)
    assert abs(gapper_scale(values) - 5) < 0.2


def test_robust_sigma_is_off_by_default(tmp_path: Path) -> None:
    """The config key switches the clipped dispersions on; without it they stay off."""
    assert Cluster(identifier="Test").robust_sigma is False

    save_config(tmp_path / "Test", {"ra": 10.0, "dec": -5.0, "redshift": 0.3, "robust_sigma": True})
    assert cluster_init("Test", base_path=tmp_path, verbose=False).robust_sigma is True
