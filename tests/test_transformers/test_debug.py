"""Unit-Tests for 'debug' transformers."""

import logging
import warnings

import pandas as pd
import polars as pl
import pytest

from nebula.transformers.debug import PrintSchema

from ..auxiliaries import from_pandas


@pytest.fixture(name="df_pd")
def _df_pd() -> pd.DataFrame:
    return pd.DataFrame(
        [[1, {"1": "a", "2": "b"}, [10, 11]], [3, {"3": "c"}, [12, 13]]],
        columns=["a", "b", "c"],
    )


class TestPrintSchema:
    @pytest.mark.parametrize("to_nw", [True, False])
    @pytest.mark.parametrize("backend", ["pandas", "polars", "duckdb"])
    def test(self, df_pd, to_nw: bool, backend: str):
        """Test PrintSchema transformer."""
        df = from_pandas(df_pd, backend, to_nw)

        t = PrintSchema()
        df_out = t.transform(df)
        assert df is df_out  # Assert equivalence

    @pytest.mark.parametrize("to_nw", [True, False])
    @pytest.mark.parametrize("backend", ["pandas", "polars", "duckdb"])
    def test_logs_every_column_and_dtype(self, df_pd, caplog, to_nw: bool, backend: str):
        """The transformer's only observable effect is what it logs.

        Without this, deleting the logging loop leaves the suite green.
        """
        df = from_pandas(df_pd, backend, to_nw)

        with caplog.at_level(logging.INFO, logger="nebula"):
            PrintSchema().transform(df)

        logged = "\n".join(caplog.messages)
        for column in df_pd.columns:
            assert f"{column}: " in logged, f"{column!r} missing from:\n{logged}"

    def test_no_performance_warning_on_a_lazy_frame(self):
        """`.schema` on a LazyFrame warns; PrintSchema must not.

        PrintSchema is documented as an interleaved step between every step,
        so on a lazy backend a per-call warning would drown the output.
        """
        df_lazy = pl.LazyFrame({"a": [1, 2], "b": ["x", "y"]})

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            PrintSchema().transform(df_lazy)
