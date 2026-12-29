"""Tests for the surface-brightness profile in cluster_pipeline.xray.analysis.

These use a small synthetic image, with no external data or network access.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.wcs import WCS

from cluster_pipeline.xray.analysis import profile_between_points

ARCSEC_PER_PIXEL = 10.0
N_PIXELS = 121


@pytest.mark.parametrize("dec", [40.0, -52.5])
def test_profile_spans_the_sky_between_its_endpoints(dec: float) -> None:
    """A profile between two sky positions covers them, north or south of the equator."""
    center = (N_PIXELS + 1) / 2
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [center, center]
    wcs.wcs.cdelt = [-ARCSEC_PER_PIXEL / 3600, ARCSEC_PER_PIXEL / 3600]
    wcs.wcs.crval = [52.5, dec]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    columns = np.tile(np.arange(N_PIXELS, dtype=float), (N_PIXELS, 1))

    left = wcs.pixel_to_world(10, center - 1)
    right = wcs.pixel_to_world(110, center - 1)
    distance, values, _, _ = profile_between_points(
        columns, wcs, (left.ra.deg, left.dec.deg), (right.ra.deg, right.dec.deg), n_samples=101,
    )

    assert distance[-1] == pytest.approx(100 * ARCSEC_PER_PIXEL, rel=1e-3)
    assert values[0] == pytest.approx(10, abs=0.01)
    assert values[-1] == pytest.approx(110, abs=0.01)
