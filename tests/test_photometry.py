"""Tests for catalog/photometry.py — the paged Legacy query.

All offline: the Data Lab transport is monkeypatched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import astropy.units as u
import pandas as pd
from astropy.coordinates import SkyCoord

from cluster_pipeline.catalog import photometry
from cluster_pipeline.catalog.photometry import query_legacy

if TYPE_CHECKING:
    import pytest

COORD = SkyCoord(150.0 * u.deg, 2.0 * u.deg)


def _page(n_rows: int, start: int) -> pd.DataFrame:
    """A page of Tractor rows as the Legacy query returns them."""
    return pd.DataFrame({"ra": [150.0 + 1e-4 * (start + i) for i in range(n_rows)],
                         "dec": [2.0] * n_rows,
                         "mag_g": [21.0] * n_rows, "mag_r": [20.0] * n_rows,
                         "mag_i": [19.5] * n_rows})


def test_pages_are_joined_until_a_short_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """Full pages keep the query going; a short page ends it."""
    pages = [_page(2, 0), _page(2, 2), _page(1, 4)]
    queries = []

    def serve_pages(query: str, *, label: str) -> pd.DataFrame:
        queries.append(query)
        return pages[len(queries) - 1]

    monkeypatch.setattr(photometry, "run_query", serve_pages)
    result_df = query_legacy(COORD, 3.0, step=2)
    assert len(result_df) == 5
    assert len(queries) == 3
    assert "OFFSET 4" in queries[2]
