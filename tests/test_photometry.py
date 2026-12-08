"""Tests for catalog/photometry.py — the paged Legacy query and its archive.

All offline: the Data Lab transport is monkeypatched.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import astropy.units as u
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord

from cluster_pipeline.catalog import photometry
from cluster_pipeline.catalog.photometry import query_legacy, run_photometry

if TYPE_CHECKING:
    from pathlib import Path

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


def test_a_failed_page_returns_no_partial_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """A page that fails on every route raises rather than returning the pages before it."""
    calls = []

    def first_page_then_outage(query: str, *, label: str) -> pd.DataFrame:
        calls.append(query)
        if len(calls) > 1:
            raise RuntimeError("every Data Lab route failed")
        return _page(2, 0)

    monkeypatch.setattr(photometry, "run_query", first_page_then_outage)
    with pytest.raises(RuntimeError, match="every Data Lab route failed"):
        query_legacy(COORD, 3.0, step=2)


def test_a_survey_outage_keeps_the_earlier_catalog(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """An outage writes nothing, so the catalog from an earlier run stays in place."""
    earlier = tmp_path / "photometry_legacy.csv"
    earlier.write_text("RA,Dec,gmag\n150.0,2.0,21.0\n")

    def routes_down(query: str, *, label: str) -> pd.DataFrame:
        raise RuntimeError("every Data Lab route failed")

    monkeypatch.setattr(photometry, "run_query", routes_down)
    cluster = SimpleNamespace(coords=COORD, photometry_path=str(tmp_path),
                              ensure_directories=lambda: None)
    catalogs = run_photometry(cluster, surveys=["legacy"])
    assert catalogs["legacy"].empty
    assert earlier.read_text() == "RA,Dec,gmag\n150.0,2.0,21.0\n"

