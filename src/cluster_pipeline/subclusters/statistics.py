#!/usr/bin/env python3
"""
statistics.py

Stage 7: Subcluster Statistics and Redshift Analysis
---------------------------------------------------------

Statistical analysis of subclusters and cluster redshift distributions:
GMM fitting with BIC model selection, biweight velocity dispersions,
KS / Anderson-Darling normality tests, BCG velocity offsets, and group
kinematics. Generates redshift/velocity histograms and a LaTeX
deluxetable of subcluster properties.

Data products:
  - subcluster_stats_field.csv      Per-component normality stats (field)
  - subcluster_stats_cluster.csv    Per-component normality stats (cluster)
  - gmm_bic.csv                     GMM BIC vs. n_components (cluster fit)
  - Tables/{id}_subclusters.tex     Subcluster summary deluxetable
  - Tables/BCG_velocity_pairs.csv   Pairwise BCG-BCG velocity differences
  - subclusters.csv                 Per-subcluster definitions + BCG dv
  - Tables/subcluster_kinematics.csv  Clipped dispersions with bootstrap
                                    errors (only with robust_sigma)
  - Images/*.pdf                    GMM/velocity histograms, per-component stats

Requirements:
  - numpy, pandas, scipy, scikit-learn, astropy, matplotlib
  - Combined spectroscopic redshift catalog (combined_redshifts.csv)
  - BCGs.csv with columns: BCG_priority, z, sigma_z
  - Subcluster objects with populated spec_members DataFrames

Notes:
  - Velocity dispersions use astropy biweight_location / midvariance
    (outlier-robust) rather than plain mean/std.
  - robust_dispersion() adds iterative clipping and bootstrap errors, and
    switches to the gapper for small samples (Beers et al. 1990).
  - Delta-v uses the cluster rest frame: dv = c*(z2-z1)/(1+z_mean).
  - Plotting is delegated to plotting.subclusters via lazy import to keep
    analysis and visualization separated.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

from sklearn.mixture import GaussianMixture

from astropy.table import Table
from astropy.stats import biweight_location, biweight_midvariance, biweight_scale
from astropy.constants import c
from astropy import units as u

import scipy.stats

from cluster_pipeline.plotting.common import finalize_figure
from cluster_pipeline.constants import (
    DEFAULT_LABELS,
    TEXT_WIDTH_IN,
    DEFAULT_GMM_MAX_COMPONENTS,
    DEFAULT_GMM_MIN_GALAXIES,
    DEFAULT_GMM_BROAD_THRESHOLD,
    GAUSSIAN_SIGMA_MULTIPLIER,
    DEFAULT_AD_MC_SAMPLES,
    DEFAULT_AD_SEED,
    DEFAULT_CLIP_SIGMA,
    DEFAULT_BIWEIGHT_MIN_N,
    DEFAULT_DISPERSION_MIN_N,
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
)

if TYPE_CHECKING:
    from cluster_pipeline.models.cluster import Cluster
    from cluster_pipeline.models.subcluster import Subcluster


def fit_gaussian_model(z, max_components=DEFAULT_GMM_MAX_COMPONENTS, min_galaxies=DEFAULT_GMM_MIN_GALAXIES, broad_threshold=DEFAULT_GMM_BROAD_THRESHOLD, verbose=True):
    """
    Fit a Gaussian Mixture Model (GMM) to 1D redshift data, selecting the optimal
    number of components using BIC and filtering out broad or sparse components.

    Parameters
    ----------
    z : array-like, shape (N,)
        1D array of redshift values (e.g., all cluster or field member redshifts).
    max_components : int, optional
        Maximum number of GMM components to try (default: 8).
    min_galaxies : int, optional
        Minimum number of galaxies required for a Gaussian to be considered valid (default: 8).
    broad_threshold : float, optional
        Exclude any Gaussian with stddev (sigma) >= this value (default: 0.05).

    Returns
    -------
    valid_gaussians : list of tuples
        List of subclusters: (z_low_fit, z_high_fit, mean, std, weight) for each retained Gaussian.
    fit_info : dict
        Dictionary with all fitted GMM parameters and BICs for diagnostics:
            - means: array, shape (N_best,)
            - stds: array, shape (N_best,)
            - weights: array, shape (N_best,)
            - best_n: int, number of selected components
            - bics: list of float, BIC for each n
            - best_model: trained GaussianMixture object (scikit-learn)
            - z_low, z_high: min and max of fitted data
    """
    z_subset = np.array(z, dtype=float)
    if z_subset.size == 0:
        raise ValueError("Input redshift array is empty!")

    z_low, z_high = z_subset.min(), z_subset.max()

    z_subset_reshape = z_subset.reshape(-1, 1)
    if verbose:
        print(f"Fitting max {max_components} component GMM to {len(z_subset)} galaxies in range ({z_low}, {z_high})")

    # Fit GMM with BIC selection
    bics = []
    models = []
    for n in range(1, max_components + 1):
        gmm = GaussianMixture(n_components=n, covariance_type='full', random_state=42)
        gmm.fit(z_subset_reshape)
        bics.append(gmm.bic(z_subset_reshape))
        models.append(gmm)
        if verbose:
            print(f"  - BIC(n={n}): {bics[-1]:.2f}")

    best_idx = np.argmin(bics)
    if verbose:
        print(f"  -> Best model: n={best_idx+1} with BIC={bics[best_idx]:.2f}")
    best_model = models[best_idx]
    best_n = best_model.n_components
    print(f"Selected {best_n} components (min BIC at n={best_n})")

    means = best_model.means_.flatten()
    stds = np.sqrt(best_model.covariances_).flatten()
    weights = best_model.weights_

    # Sort by mean (for cleaner downstream processing)
    sorted_indices = np.argsort(means)
    means = means[sorted_indices]
    stds = stds[sorted_indices]
    weights = weights[sorted_indices]

    # Filter out broad Gaussians and those with too few galaxies
    valid_gaussians = []
    for i, (mean, std, weight) in enumerate(zip(means, stds, weights)):
        z_low_fit, z_high_fit = mean - GAUSSIAN_SIGMA_MULTIPLIER * std, mean + GAUSSIAN_SIGMA_MULTIPLIER * std
        N_local = np.sum((z_subset > mean - std) & (z_subset < mean + std))
        if verbose:
            msg = (
                f"  - Gaussian {i+1}: mean={mean:.5f}, std={std:.5f}, weight={weight:.3f}, N={N_local}"
                f"{' [filtered]' if (std >= broad_threshold or N_local < min_galaxies) else ''}"
            )
            print(msg)
        if std < broad_threshold and N_local >= min_galaxies:
            valid_gaussians.append((z_low_fit, z_high_fit, mean, std, weight))

    # Prepare fit info
    fit_info = dict(
        means=means,
        stds=stds,
        weights=weights,
        best_n=best_n,
        bics=bics,
        best_model=best_model,
        z_low=z_low,
        z_high=z_high,
    )

    return valid_gaussians, fit_info


def make_stats_table(
    z,
    gaussian_fits,
    bins=12,
    prefix="subcluster",
    make_plots=True,
    save_plots=True,
    show_plots=True,
    save_path=None,
    verbose=False,
):
    """
    Computes and plots statistics for each subcluster defined by Gaussian fits, including
    Kolmogorov-Smirnov and Anderson-Darling tests, and generates a LaTeX table.

    Reports the Anderson-Darling statistic and a Monte-Carlo p-value for the
    null hypothesis that the redshifts are normally distributed. The p-value
    comes from scipy's ``goodness_of_fit`` parametric bootstrap (statistic="ad"),
    which correctly accounts for the mean/variance being estimated from the
    sample. A fixed RNG seed makes the p-value reproducible across runs.
    """

    def _ad_normality(z_subset: np.ndarray) -> tuple[float, float]:
        """
        Anderson-Darling normality test (estimated mean/variance) with a
        Monte-Carlo p-value.

        Uses ``scipy.stats.goodness_of_fit`` with a fixed RNG seed, so the
        p-value is deterministic across runs. Returns ``(nan, nan)`` for
        degenerate samples (N < 3 or zero variance) and on any solver error.

        Returns
        -------
        ad_stat, ad_p : float, float
        """
        z_subset = np.asarray(z_subset, dtype=float)
        if z_subset.size < 3 or not np.isfinite(np.std(z_subset)) or np.std(z_subset) == 0:
            return np.nan, np.nan
        try:
            res = scipy.stats.goodness_of_fit(
                scipy.stats.norm, z_subset, statistic="ad",
                n_mc_samples=DEFAULT_AD_MC_SAMPLES,
                rng=np.random.default_rng(DEFAULT_AD_SEED),
            )
            return float(res.statistic), float(res.pvalue)
        except Exception:
            return np.nan, np.nan

    stats_list = []
    stats_values = []

    z = np.asarray(z, dtype=float)

    for i, (z_low, z_high, mean, std, weight) in enumerate(gaussian_fits):
        # Create the mask
        mask = (z_low < z) & (z < z_high)
        z_subset = z[mask]
        N = len(z_subset)

        if N == 0:
            print(f"Skipping subcluster {i+1} (no data in range).")
            stats_list.append([i + 1, z_low, z_high, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, "No data"])
            stats_values.append(None)
            continue

        # Normal parameters from the data in this range
        subset_mean = float(np.mean(z_subset))
        subset_std = float(np.std(z_subset, ddof=1)) if N > 1 else 0.0

        # KS test (only meaningful if std>0 and N>=2)
        if N >= 2 and subset_std > 0:
            ks_statistic, ks_p_value = scipy.stats.ks_1samp(
                z_subset,
                scipy.stats.norm(loc=subset_mean, scale=subset_std).cdf,
                method="auto",
            )
        else:
            ks_statistic, ks_p_value = np.nan, np.nan

        # AD statistic + Monte-Carlo p-value (estimated-parameter normality test)
        ad_stat, ad_p_value = _ad_normality(z_subset)

        # Normality verdict from the AD p-value (alpha = 0.05)
        if np.isfinite(ad_p_value):
            ad_normality = "Reject normality" if ad_p_value < 0.05 else "Consistent with normal"
        else:
            ad_normality = "Insufficient data"

        # Store row (AD statistic + Monte-Carlo p-value + verdict)
        stats_list.append([
            i + 1,
            round(float(z_low), 3),
            round(float(z_high), 3),
            round(subset_mean, 4),
            round(subset_std, 5),
            round(ks_statistic, 4) if np.isfinite(ks_statistic) else np.nan,
            round(ks_p_value, 4) if np.isfinite(ks_p_value) else np.nan,
            round(ad_stat, 4) if np.isfinite(ad_stat) else np.nan,
            round(ad_p_value, 4) if np.isfinite(ad_p_value) else np.nan,
            ad_normality,
        ])

        stats_values.append({
            "Subcluster": i + 1,
            "z_min": float(z_low),
            "z_max": float(z_high),
            "Mean": subset_mean,
            "Std Dev": subset_std,
            "KS Stat": ks_statistic,
            "KS p-value": ks_p_value,
            "AD Stat": ad_stat,
            "AD p-value": ad_p_value,
            "Normality": ad_normality,
        })

        if verbose:
            print("")
            print(f"-------------- Stats Summary: Subcluster {i+1} --------------")
            print(f"          KS Test Statistic: {ks_statistic}")
            print(f"                 KS p-value: {ks_p_value}")
            print(f" Anderson-Darling Statistic: {ad_stat}")
            print(f"   Anderson-Darling p-value: {ad_p_value}")
            print(f"                  Normality: {ad_normality}")
            print("---------------------------------------------------------------")
            print("")

        if make_plots:
            fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.55))

            # Histogram + PDF
            axes[0].hist(z_subset, bins=bins, density=True, alpha=0.6, color="b")
            if N >= 2 and subset_std > 0:
                x_pdf = np.linspace(np.min(z_subset), np.max(z_subset), 100)
                pdf = scipy.stats.norm.pdf(x_pdf, subset_mean, subset_std)
                axes[0].plot(x_pdf, pdf, "r--", label=f"Normal PDF (z={subset_mean:.3f}, std={subset_std:.3f})")
                axes[0].legend(loc="upper left")

            axes[0].set_xlabel("z")
            axes[0].xaxis.set_major_locator(MultipleLocator(0.005))
            axes[0].xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            axes[0].set_ylabel("Density")
            axes[0].set_title(f"Histogram & PDF\n({z_low:.3f} < z < {z_high:.3f})")

            # ECDF vs Normal CDF
            x_ecdf = np.sort(z_subset)
            y_ecdf = np.arange(1, N + 1) / N
            axes[1].plot(x_ecdf, y_ecdf, label="Empirical CDF")

            if N >= 2 and subset_std > 0:
                cdf = scipy.stats.norm.cdf(x_ecdf, subset_mean, subset_std)
                axes[1].plot(x_ecdf, cdf, "r--", label="Normal CDF")

            axes[1].set_xlabel("z")
            axes[1].xaxis.set_major_locator(MultipleLocator(0.005))
            axes[1].xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            axes[1].set_ylabel("Cumulative Probability")
            axes[1].set_title("ECDF vs Normal CDF")
            axes[1].legend(loc="upper left")

            plt.tight_layout()
            finalize_figure(
                fig,
                save_path=save_path,
                save_plots=save_plots,
                show_plots=show_plots,
                filename=f"{prefix}_{i+1}_stats.pdf",
            )

    # Convert list to Astropy Table
    col_names = [
        "Subcluster",
        "z_min",
        "z_max",
        "Mean",
        "Std Dev",
        "KS Stat",
        "KS p-value",
        "AD Stat",
        "AD p-value",
        "Normality",
    ]
    stats_table = Table(rows=stats_list, names=col_names)

    if verbose:
        print(stats_table)
    return stats_table, stats_values


def velocity_dispersion(zs):
    z_mean = biweight_location(zs)
    vels = c.to('km/s').value * (zs - z_mean) / (1 + z_mean)
    return z_mean, np.sqrt(biweight_midvariance(vels)), vels


def gapper_scale(values: np.ndarray) -> float:
    """Estimate the scale of a sample from the gaps between its sorted values.

    Parameters
    ----------
    values : np.ndarray
        Sample values, at least two.

    Returns
    -------
    scale : float
        Gapper scale, equal to the standard deviation for a Gaussian sample.

    Notes
    -----
    - Less sensitive to outliers than the standard deviation, and more stable
      than the biweight for small samples (Beers et al. 1990).
    """
    ordered = np.sort(values)
    n_values = ordered.size
    weights = np.arange(1, n_values) * np.arange(n_values - 1, 0, -1)
    scale = np.sqrt(np.pi) / (n_values * (n_values - 1)) * np.sum(weights * np.diff(ordered))
    return float(scale)


def _clipped_dispersion(redshifts: np.ndarray, clip_sigma: float) -> tuple[float, float, int]:
    """Clip velocity outliers iteratively and measure the surviving sample.

    Parameters
    ----------
    redshifts : np.ndarray
        Member redshifts, at least DEFAULT_DISPERSION_MIN_N.
    clip_sigma : float
        Clipping threshold in units of the dispersion.

    Returns
    -------
    z_mean : float
        Biweight mean redshift of the surviving members.
    sigma_v : float
        Rest-frame velocity dispersion in km/s.
    n_used : int
        Number of surviving members.
    """
    kept = redshifts
    while True:
        z_mean = biweight_location(kept)
        velocities = c.to('km/s').value * (kept - z_mean) / (1 + z_mean)
        if kept.size >= DEFAULT_BIWEIGHT_MIN_N:
            sigma_v = biweight_scale(velocities)
        else:
            sigma_v = gapper_scale(velocities)

        inside = np.abs(velocities) <= clip_sigma * sigma_v
        if inside.all() or inside.sum() < DEFAULT_DISPERSION_MIN_N:
            return float(z_mean), float(sigma_v), kept.size
        kept = kept[inside]


def robust_dispersion(
    redshifts: np.ndarray,
    *,
    clip_sigma: float = DEFAULT_CLIP_SIGMA,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, float | int | str]:
    """Measure a clipped velocity dispersion with bootstrap errors.

    Parameters
    ----------
    redshifts : np.ndarray
        Member redshifts. Non-finite values are ignored.
    clip_sigma : float
        Iterative clipping threshold in units of the dispersion. [default: 3.0]
    n_bootstrap : int
        Number of bootstrap resamples. [default: 1000]
    seed : int
        Random seed for the resampling. [default: 1234]

    Returns
    -------
    kinematics : dict[str, float | int | str]
        n_spec, n_used, z_mean, z_mean_err, sigma_v, sigma_v_err, sigma_v_16,
        sigma_v_84 (km/s) and estimator (biweight, gapper or none).

    Notes
    -----
    - The estimator is the biweight scale for DEFAULT_BIWEIGHT_MIN_N or more
      surviving members and the gapper below that.
    - Each resample is clipped again, so the errors include the uncertainty in
      which members survive. Errors are half the 16th-84th percentile range.
    - Below DEFAULT_DISPERSION_MIN_N members only the mean redshift is reported.
    """
    finite = np.asarray(redshifts, dtype=float)
    finite = finite[np.isfinite(finite)]
    kinematics = {
        "n_spec": finite.size, "n_used": finite.size,
        "z_mean": float(np.mean(finite)) if finite.size else np.nan, "z_mean_err": np.nan,
        "sigma_v": np.nan, "sigma_v_err": np.nan, "sigma_v_16": np.nan, "sigma_v_84": np.nan,
        "estimator": "none",
    }
    if finite.size < DEFAULT_DISPERSION_MIN_N:
        return kinematics

    z_mean, sigma_v, n_used = _clipped_dispersion(finite, clip_sigma)
    rng = np.random.default_rng(seed)
    resamples = rng.choice(finite, size=(n_bootstrap, finite.size))
    draws = np.array([_clipped_dispersion(resample, clip_sigma)[:2] for resample in resamples])
    z_low, z_high = np.percentile(draws[:, 0], [16, 84])
    sigma_low, sigma_high = np.percentile(draws[:, 1], [16, 84])

    kinematics.update({
        "n_used": n_used,
        "z_mean": z_mean, "z_mean_err": (z_high - z_low) / 2,
        "sigma_v": sigma_v, "sigma_v_err": (sigma_high - sigma_low) / 2,
        "sigma_v_16": sigma_low, "sigma_v_84": sigma_high,
        "estimator": "biweight" if n_used >= DEFAULT_BIWEIGHT_MIN_N else "gapper",
    })
    return kinematics


def write_robust_kinematics(cluster: Cluster, subclusters: list[Subcluster]) -> pd.DataFrame:
    """Write clipped dispersions for the whole cluster and each subcluster.

    Parameters
    ----------
    cluster : Cluster
        Cluster with z_min, z_max, spec_file and tables_path.
    subclusters : list[Subcluster]
        Subclusters with spec_members populated.

    Returns
    -------
    kinematics_df : pd.DataFrame
        One row per sample, also written to Tables/subcluster_kinematics.csv.
        The first row holds every spectroscopic member in the redshift window.
    """
    spec_z = pd.read_csv(cluster.spec_file)["z"].to_numpy()
    samples = {"All members": spec_z[(spec_z > cluster.z_min) & (spec_z < cluster.z_max)]}
    for sub in subclusters:
        samples[sub.label] = sub.spec_members["z"].to_numpy()

    kinematics_df = pd.DataFrame(
        [{"sample": label, **robust_dispersion(redshifts)} for label, redshifts in samples.items()]
    )
    kinematics_df.to_csv(Path(cluster.tables_path) / "subcluster_kinematics.csv", index=False)
    return kinematics_df


def get_velocities(gaussians, z, verbose=False):
    # Analyze each spectroscopic group
    vel_data = []
    z_data = []
    for i, (z_low, z_high, mean, std, weight) in enumerate(gaussians):
        z_vals = z[(z >= z_low) & (z < z_high)]
        z_mean, sigma_v, velocities = velocity_dispersion(z_vals)
        vel_data.append((velocities, z_mean, sigma_v))
        z_data.append(z_vals)
        if verbose:
            print(f"Subcluster {i+1}: N={len(z_vals)} | z\u0304 = {z_mean:.5f} | \u03c3_v = {sigma_v:.1f} km/s")

    return vel_data, z_data


def process_redshifts(cluster, z_min_field=0, z_max_field=1.5, input_csv=None, output_folder=None, max_components=None, save_plots=True, show_plots=True, verbose=True):
    # Lazy import — plotting functions live in plotting module to maintain separation
    from cluster_pipeline.plotting.subclusters import plot_gmm_histogram, plot_stacked_velocity_histograms

    # -- Load Redshift Data --
    if input_csv is None:
        redshift_csv = os.path.join(cluster.redshift_path, "combined_redshifts.csv")
    else:
        redshift_csv = input_csv
    redshifts_df = pd.read_csv(redshift_csv)
    if not {'z','RA','Dec'}.issubset(redshifts_df.columns):
        raise ValueError(f"CSV {redshift_csv} missing required columns (z, RA, Dec)")

    z = redshifts_df['z'].values
    z_field = z[(z_min_field < z) & (z < z_max_field)]
    z_cluster = z[(cluster.z_min < z) & (z < cluster.z_max)]

    kwargs = {}
    if max_components is not None:
        kwargs['max_components'] = max_components

    # -- Fit Gaussians for entire range --
    if verbose:
        print(f"Fitting Gaussians in field range ({z_min_field}, {z_max_field})")
    gaussians_field, fit_info_field = fit_gaussian_model(z_field, broad_threshold=0.05, verbose=verbose, **kwargs)
    if verbose:
        print(f"Identified {len(gaussians_field)} clusters.")

    # -- Fit Gaussians for cluster only--
    if verbose:
        print(f"Fitting Gaussians in cluster range ({cluster.z_min}, {cluster.z_max})")
    gaussians, fit_info = fit_gaussian_model(z_cluster, broad_threshold=0.02, max_components=2, min_galaxies = 4, verbose=verbose, **kwargs)
    if verbose:
        print(f"Identified {len(gaussians)} subclusters.")

    # -- Output subcluster stats --
    if output_folder is None:
        output_folder = cluster.redshift_path

    image_folder = os.path.join(output_folder, "Images")
    os.makedirs(image_folder, exist_ok=True)

    stats_table_field, _ = make_stats_table(z_field, gaussians_field, prefix="field", make_plots=True, save_plots=save_plots, show_plots=show_plots, save_path=image_folder, verbose=verbose)
    stats_table_cluster, _  = make_stats_table(z_cluster, gaussians, prefix="cluster", make_plots=True, save_plots=save_plots, show_plots=show_plots, save_path=image_folder, verbose=verbose)

    stats_path_field = os.path.join(output_folder, "subcluster_stats_field.csv")
    stats_table_field.write(stats_path_field, format="csv", overwrite=True)
    print(f"Stats table written to {stats_path_field}")

    stats_path_cluster = os.path.join(output_folder, "subcluster_stats_cluster.csv")
    stats_table_cluster.write(stats_path_cluster, format="csv", overwrite=True)
    print(f"Stats table written to {stats_path_cluster}")

    # GMM model-selection BICs for the cluster-range fit
    bics = fit_info.get("bics", [])
    bic_path = os.path.join(output_folder, "gmm_bic.csv")
    pd.DataFrame({
        "n_components": list(range(1, len(bics) + 1)),
        "bic": bics,
    }).to_csv(bic_path, index=False)
    print(f"GMM BICs written to {bic_path}")



    # -- Plot results --
    plot_path = os.path.join(image_folder, "redshift_histogram_field.pdf")
    field_colors = plot_gmm_histogram(z_field, gaussians_field, fit_info=fit_info_field,  plot_total=True, save_path=plot_path, save_plots=save_plots, show_plots=show_plots)

    plot_path = os.path.join(image_folder, "redshift_histogram_cluster.pdf")
    cluster_colors = plot_gmm_histogram(z_cluster, gaussians, fit_info=fit_info, plot_total=True, save_path=plot_path, save_plots=save_plots, show_plots=show_plots)

    vel_data_field, _ = get_velocities(gaussians_field, z_field)
    vel_data_cluster, _ = get_velocities(gaussians, z_cluster)

    vel_path = os.path.join(image_folder, "velocity_histograms_field.pdf")
    plot_stacked_velocity_histograms(vel_data_field, bins=25, color=field_colors, combined_color='orange', save_path=vel_path, save_plots=save_plots, show_plots=show_plots)
    vel_path = os.path.join(image_folder, "velocity_histograms_cluster.pdf")
    plot_stacked_velocity_histograms(vel_data_cluster, bins=25, color=cluster_colors, combined_color='orange', with_all=True, save_path=vel_path, save_plots=save_plots, show_plots=show_plots)


def analyze_group(subclusters: list, verbose=False) -> dict:
    """Compute velocity dispersion for each subcluster's spectroscopic members.

    Parameters
    ----------
    subclusters : list[Subcluster]
        Subclusters with .spec_members populated.
    verbose : bool, optional
        If True, print per-subcluster stats. [default: False]

    Returns
    -------
    dict
        Per-subcluster stats: {label: {"z_mean": ..., "sigma_v": ..., "n_spec": ...}}
    """
    results = {}
    for sub in subclusters:
        if sub.spec_members is None or len(sub.spec_members) == 0:
            print(f"Subcluster {sub.label}: no spectroscopic members, skipping.")
            continue
        z_vals = sub.spec_members['z'].values
        z_mean, sigma_v, velocities = velocity_dispersion(z_vals)
        results[sub.label] = {
            "z_mean": z_mean,
            "sigma_v": sigma_v,
            "n_spec": len(z_vals),
            "velocities": velocities,
            "z_vals": z_vals,
        }
        if verbose:
            print(
                f"Subcluster {sub.label}: N={len(z_vals)} | "
                f"$\\bar{{z}}$ = {z_mean:.5f} | $\\sigma_v$ = {sigma_v:.1f} km/s"
            )
    return results


def _los_dv(z1, z2):
    """Line-of-sight velocity difference between two redshifts."""
    zbar = (z1 + z2) / 2
    return c.to('km/s').value * (z2 - z1) / (1.0 + zbar), zbar


def _los_dv_err_from_sigmaz(sigmaz, z_ref):
    """Uncertainty on delta-v from BCG redshift error."""
    if sigmaz is None or (isinstance(sigmaz, float) and np.isnan(sigmaz)):
        return None
    return c.to('km/s').value * sigmaz / (1.0 + z_ref)


def _write_bcg_pairs_csv(bcg_df, out_csv):
    """Write pairwise BCG-BCG velocity difference CSV."""
    df = bcg_df.copy()
    df = df[df["BCG_priority"].notna() & df["z"].notna()].copy()
    if df.empty:
        pd.DataFrame([], columns=[
            "bcg_i", "bcg_j", "z_i", "z_j", "sigma_z_i", "sigma_z_j",
            "z_mean_pair", "dv_kms", "dv_err_kms", "abs_dv_kms"
        ]).to_csv(out_csv, index=False)
        return

    df["BCG_priority"] = df["BCG_priority"].astype(int)
    if "sigma_z" not in df.columns:
        df["sigma_z"] = np.nan

    rows = []
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            zi = float(df.iloc[i]["z"])
            zj = float(df.iloc[j]["z"])
            szi = None if pd.isna(df.iloc[i]["sigma_z"]) else float(df.iloc[i]["sigma_z"])
            szj = None if pd.isna(df.iloc[j]["sigma_z"]) else float(df.iloc[j]["sigma_z"])

            dv, zbar = _los_dv(zi, zj)
            dv_err = None
            if szi is not None and szj is not None:
                dv_err = c.to('km/s').value * np.sqrt(szi**2 + szj**2) / (1.0 + zbar)

            rows.append({
                "bcg_i": int(df.iloc[i]["BCG_priority"]),
                "bcg_j": int(df.iloc[j]["BCG_priority"]),
                "z_i": zi, "z_j": zj,
                "sigma_z_i": "" if szi is None else szi,
                "sigma_z_j": "" if szj is None else szj,
                "z_mean_pair": zbar,
                "dv_kms": dv,
                "dv_err_kms": "" if dv_err is None else dv_err,
                "abs_dv_kms": abs(dv),
            })

    pd.DataFrame(rows).to_csv(out_csv, index=False)


def _write_subclusters_csv(cluster, subclusters, bcg_dv_kms, bcg_dv_err_kms):
    """Write subclusters.csv: per-subcluster definitions, group info, and BCG dv.

    Recreates the original-pipeline ``subclusters.csv`` artifact fresh from the
    Subcluster objects (defined in config.yaml) plus the computed per-subcluster
    BCG velocity offsets.
    """
    # group_id -> z-range of that group's dominant subcluster
    group_zrange = {
        sub.group_id: sub.z_range
        for sub in subclusters
        if sub.group_id is not None and sub.is_dominant
    }
    rows = []
    for i, sub in enumerate(subclusters):
        gzr = group_zrange.get(sub.group_id, sub.z_range)
        rows.append({
            "bcg_id":            sub.bcg_id,
            "bcg_label":         sub.label,
            "color":             sub.color,
            "radius":            sub.radius_arcmin,
            "z_range_min":       sub.z_range[0],
            "z_range_max":       sub.z_range[1],
            "group_id":          sub.group_id,
            "is_dominant":       int(sub.is_dominant),
            "group_members":     str(tuple(sub.group_members)) if sub.group_members else "",
            "group_label":       sub.group_label,
            "group_color":       sub.group_color,
            "group_z_range_min": gzr[0],
            "group_z_range_max": gzr[1],
            "bcg_dv_kms":        bcg_dv_kms[i],
            "bcg_dv_err_kms":    bcg_dv_err_kms[i],
        })
    pd.DataFrame(rows, columns=[
        "bcg_id", "bcg_label", "color", "radius", "z_range_min", "z_range_max",
        "group_id", "is_dominant", "group_members", "group_label", "group_color",
        "group_z_range_min", "group_z_range_max", "bcg_dv_kms", "bcg_dv_err_kms",
    ]).to_csv(cluster.subcluster_file, index=False)
    print(f"Subclusters summary written to {cluster.subcluster_file}")


def build_subcluster_summary(
    cluster,
    subclusters: list,
    update_csv=True,
):
    """
    Summarize subcluster kinematics and BCG offsets.

    This function:
      - Uses Subcluster objects for BCG redshifts and identifiers
      - Computes subcluster stats via velocity_dispersion on spec_members
      - Computes BCG delta v relative to the subcluster mean and its uncertainty
      - Writes a LaTeX deluxetable (.tex) into cluster.tables_path
      - Writes pairwise BCG-BCG delta v CSV into cluster.tables_path
      - Writes subclusters.csv (per-subcluster definitions + bcg_dv) into cluster_path

    Parameters
    ----------
    cluster : Cluster
        Cluster object with:
          - bcg_file : str  -> path to BCGs.csv
          - tables_path : str -> output directory for LaTeX/CSV
          - cluster_path : str -> cluster data directory
          - identifier : str   -> e.g., "RMJ 2135"
          - spec_file : str -> path to combined spec catalog
          - subcluster_file : str -> output path for subclusters.csv
    subclusters : list[Subcluster]
        Subcluster objects with spec_members populated.
    update_csv : bool
        If True, (re)write subclusters.csv with the per-subcluster summary
        (definitions, group info, and BCG velocity offsets). [default: True]

    Returns
    -------
    outputs : dict
        {
          'tex_path': str,
          'pairs_csv': str,
          'bcg_dv_kms': list[float or None],
          'bcg_dv_err_kms': list[float or None],
          'group_stats': dict,  # from analyze_group
        }

    Notes
    -----
    - Delta v is computed in the standard cluster rest frame:
        dv = c * (z2 - z1) / (1 + z_mean)
      where z_mean = (z1 + z2)/2, c in km/s.
    - For the BCG vs subcluster mean, the uncertainty uses only sigma_z of the BCG:
        sigma = c * sigma_z / (1 + z_mean)
    """

    from cluster_pipeline.io.tables import export_subcluster_summary_table

    bcg_df = pd.read_csv(cluster.bcg_file)

    # -- Read spectroscopy data --
    df_spec = pd.read_csv(cluster.spec_file)
    z_all = df_spec['z'].values

    # -- Select cluster members --
    mask_members = (z_all > cluster.z_min) & (z_all < cluster.z_max)
    z_members = z_all[mask_members]
    n_members = len(z_members)
    z_mean_all, sigma_v_all, _ = velocity_dispersion(z_members)
    cluster_props = [z_mean_all, sigma_v_all, n_members]


    required = {"BCG_priority", "z"}
    missing = required - set(bcg_df.columns)
    if missing:
        raise ValueError(f"BCGs.csv missing required column(s): {', '.join(sorted(missing))}")
    if "sigma_z" not in bcg_df.columns:
        bcg_df["sigma_z"] = np.nan

    # Build BCG info from Subcluster objects
    bcg_z_list = []
    bcg_sigz_list = []
    bcg_id_str = []
    for sub in subclusters:
        bcg_label = sub.primary_bcg.label
        if not bcg_label or bcg_label == str(sub.bcg_id):
            bcg_label = DEFAULT_LABELS[(sub.bcg_id - 1) % len(DEFAULT_LABELS)]
        bcg_id_str.append(bcg_label)
        bcg_z_list.append(sub.primary_bcg.z)
        bcg_sigz_list.append(sub.primary_bcg.sigma_z)

    # Compute subcluster stats
    group_stats = analyze_group(subclusters)

    # Compute BCG delta v and sigma per subcluster
    bcg_dv_kms, bcg_dv_err_kms = [], []
    for i, sub in enumerate(subclusters):
        stats = group_stats.get(sub.label)
        if stats is None:
            bcg_dv_kms.append(None)
            bcg_dv_err_kms.append(None)
            continue
        z_mean = stats["z_mean"]
        z_bcg = bcg_z_list[i]
        if z_bcg is None or (isinstance(z_bcg, float) and np.isnan(z_bcg)):
            bcg_dv_kms.append(None)
            bcg_dv_err_kms.append(None)
            continue
        dv = c.to('km/s').value * (z_bcg - z_mean) / (1.0 + z_mean)
        dv_err = _los_dv_err_from_sigmaz(bcg_sigz_list[i], z_mean)
        bcg_dv_kms.append(dv)
        bcg_dv_err_kms.append(dv_err)

    # Write deluxetable
    tables_path = getattr(cluster, "tables_path", cluster.cluster_path)
    tex_path = os.path.join(tables_path, f"{cluster.identifier.replace(' ', '')}_subclusters.tex")
    os.makedirs(tables_path, exist_ok=True)
    export_subcluster_summary_table(
        cluster.identifier, subclusters, group_stats,
        bcg_z_list, bcg_id_str, cluster_props, tex_path,
    )

    # Pairwise BCG-BCG CSV
    pairs_csv = os.path.join(tables_path, "BCG_velocity_pairs.csv")
    _write_bcg_pairs_csv(bcg_df, pairs_csv)

    # Write subclusters.csv: per-subcluster definitions + BCG velocity offsets
    if update_csv:
        _write_subclusters_csv(cluster, subclusters, bcg_dv_kms, bcg_dv_err_kms)

    return {
        "tex_path": tex_path,
        "pairs_csv": pairs_csv,
        "bcg_dv_kms": bcg_dv_kms,
        "bcg_dv_err_kms": bcg_dv_err_kms,
        "group_stats": group_stats,
    }
