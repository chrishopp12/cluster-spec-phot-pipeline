"""
datalab.py

NOIRLab Data Lab Query Transport
---------------------------------------------------------

Runs one SQL query against the NOIRLab Data Lab database, which hosts the
DESI DR1 redshift tables and the Legacy Surveys Tractor catalogs. Two
routes reach the same database: the query service that Data Lab's own
client uses, then the TAP endpoint. Each route gets one attempt, limited
to DATALAB_TIMEOUT_S, so a route that hangs costs a bounded wait before the
other is tried. A route that answers is final even when it returns no rows.

Key functions:
  - run_query()                  Rows from the first Data Lab route that answers

Requirements:
  - astropy, pandas, requests

Notes:
  - Queries are PostgreSQL with the q3c extension
    ('t' = q3c_radial_query(...)), which both routes accept.
  - The query service answers in CSV; the TAP route asks for a VOTable and
    names columns by field name. A query that matches nothing still
    carries its columns.
  - When every route fails, run_query raises: an outage says nothing about
    whether the field holds sources, so it must not read as an empty one.
"""

from __future__ import annotations

import re
import warnings
from io import BytesIO, StringIO

import pandas as pd
import requests
from astropy.table import Table

# ------------------------------------
# Constants
# ------------------------------------
DATALAB_QUERY_URL = "https://datalab.noirlab.edu/query/query"
DATALAB_TAP_SYNC_URL = "https://datalab.noirlab.edu/tap/sync"

# The token Data Lab's own client sends when nobody is logged in.
DATALAB_ANON_TOKEN = "anonymous.0.0.anon_access"

DATALAB_TIMEOUT_S = 120  # one attempt on one route (seconds)


# ====================================================================
# Routes
# ====================================================================

def _query_service(query: str) -> pd.DataFrame:
    """Run one query through Data Lab's query service.

    Parameters
    ----------
    query : str
        SQL against the Data Lab database.

    Returns
    -------
    result_df : pd.DataFrame
        The rows returned; no rows when the query matched nothing.

    Raises
    ------
    RuntimeError
        When the service answers with an error.
    """
    # async=False asks for the rows in the response itself; the service
    # answers a request without it with an error message.
    response = requests.get(
        DATALAB_QUERY_URL,
        params={"sql": query, "ofmt": "csv", "async": "False"},
        headers={"X-DL-AuthToken": DATALAB_ANON_TOKEN},
        timeout=DATALAB_TIMEOUT_S,
    )
    text = response.text
    if response.status_code != 200 or text.lstrip().startswith("Error"):
        raise RuntimeError(f"HTTP {response.status_code}: {text.strip()[:200]}")
    result_df = pd.read_csv(StringIO(text))
    return result_df


def _tap(query: str) -> pd.DataFrame:
    """Run one query through Data Lab's synchronous TAP endpoint.

    Parameters
    ----------
    query : str
        SQL against the Data Lab database.

    Returns
    -------
    result_df : pd.DataFrame
        The rows returned; no rows when the query matched nothing.

    Raises
    ------
    requests.HTTPError
        When the endpoint answers with an HTTP error.
    RuntimeError
        When the answer holds no table, as a TAP error document does.
    """
    response = requests.post(
        DATALAB_TAP_SYNC_URL,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": query},
        timeout=DATALAB_TIMEOUT_S,
    )
    response.raise_for_status()
    # Columns take each field's name (the SQL column name), not its XML ID,
    # which a service may set to a placeholder such as col_0.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result_table = Table.read(BytesIO(response.content), format="votable",
                                      use_names_over_ids=True)
    except Exception as e:
        # A TAP error document states the reason in its QUERY_STATUS element.
        status = re.search(r"<INFO[^>]*QUERY_STATUS[^>]*>(.*?)</INFO>", response.text, re.DOTALL)
        detail = status.group(1).strip() if status else response.text.strip()
        raise RuntimeError(f"no table in the TAP answer: {detail[:200]}") from e
    result_df = result_table.to_pandas()
    return result_df


# ====================================================================
# Public interface
# ====================================================================

def run_query(query: str, *, label: str = "Data Lab") -> pd.DataFrame:
    """Run one query on the first Data Lab route that answers.

    Parameters
    ----------
    query : str
        SQL against the Data Lab database.
    label : str
        Log prefix. [default: "Data Lab"]

    Returns
    -------
    result_df : pd.DataFrame
        The rows returned; no rows when the query matched nothing.

    Raises
    ------
    RuntimeError
        When every route fails; the message names each route's error.
    """
    failures = []
    for name, route in (("query service", _query_service), ("TAP", _tap)):
        try:
            result_df = route(query)
        except Exception as e:
            print(f"  {label}: Data Lab {name} failed ({type(e).__name__}: {e})")
            failures.append(f"{name}: {type(e).__name__}: {e}")
            continue
        return result_df
    raise RuntimeError(f"every Data Lab route failed ({'; '.join(failures)})")
