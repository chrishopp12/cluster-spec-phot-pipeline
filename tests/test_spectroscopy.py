"""Tests for catalog/spectroscopy.py — the DESI query.

All offline: the Data Lab transport is monkeypatched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import astropy.units as u
import pandas as pd
from astropy.coordinates import SkyCoord

from cluster_pipeline.catalog import spectroscopy
from cluster_pipeline.catalog.spectroscopy import COLUMNS, query_desi

if TYPE_CHECKING:
    import pytest

COORD = SkyCoord(150.0 * u.deg, 2.0 * u.deg)


def test_desi_rows_take_the_standard_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """DESI rows arrive as RA, Dec, z, sigma_z, spec_source; a row without z is dropped."""
    answer = pd.DataFrame({"mean_fiber_ra": [150.001, 150.002], "mean_fiber_dec": [2.001, 2.002],
                           "z": [0.3, None], "zerr": [1e-5, 1e-5]})
    monkeypatch.setattr(spectroscopy, "run_query", lambda query, *, label: answer)
    result_df = query_desi(COORD, 3.0)
    assert list(result_df.columns) == COLUMNS
    assert result_df["z"].tolist() == [0.3]
    assert result_df["spec_source"].tolist() == ["DESI"]
