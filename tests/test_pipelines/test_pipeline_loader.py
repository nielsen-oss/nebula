"""Test the pipeline loader starting from YAML data."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

from nebula.pipelines.pipeline_loader import load_pipeline

from ..auxiliaries import pl_assert_equal
from .auxiliaries import DICT_EXTRA_TRANSFORMERS, ExtraTransformers, load_yaml


@pytest.mark.parametrize("pipeline_key", ["split-is-none", "split-is-empty-list"])
def test_mock_pipelines_empty_splits(pipeline_key: str):
    """Test split-pipelines with an empty split.

    The transformers in this pipeline do nothing, just count.

    Ensure the pipeline returns the same dataframe.
    """
    df_input = pd.DataFrame({"idx": np.arange(0, 20), "c1": np.arange(10, 30)})
    file_name = "empty_split.yml"
    data = load_yaml(file_name)[pipeline_key]

    def _split_func_outer(df):
        mask = df["idx"] < 10
        return {"outer_low": df[mask].copy(), "outer_hi": df[~mask].copy()}

    def _split_func_inner(df):
        mask = df["idx"] < 5
        return {"inner_low": df[mask].copy(), "inner_hi": df[~mask].copy()}

    dict_split_functions = {
        "split_func_outer": _split_func_outer,
        "split_func_inner": _split_func_inner,
    }

    pipe = load_pipeline(data, extra_functions=dict_split_functions)
    df_chk = pipe.run(df_input).sort_index()
    pd.testing.assert_frame_equal(df_input, df_chk)


def test_pipeline_loader_list_tuple():
    """Test the automatic pipeline conversion from list / tuple to dict."""
    df_input = pd.DataFrame({"idx": np.arange(0, 20), "c1": np.arange(10, 30)})
    core_pipe = [{"transformer": "AssertNotEmpty"}]

    pipe_dict = load_pipeline({"pipeline": core_pipe})
    pipe_list = load_pipeline(core_pipe, evaluate_loops=False)
    pipe_tuple = load_pipeline(tuple(core_pipe))

    pd.testing.assert_frame_equal(df_input, pipe_dict.run(df_input))
    pd.testing.assert_frame_equal(df_input, pipe_list.run(df_input))
    pd.testing.assert_frame_equal(df_input, pipe_tuple.run(df_input))


@pytest.mark.parametrize("extra_transformers", [[ExtraTransformers], DICT_EXTRA_TRANSFORMERS])
def test_extra_transformers(extra_transformers):
    df = pl.DataFrame({"a": [1, 1, 2]})

    pipe = load_pipeline([{"transformer": "Distinct"}], extra_transformers=extra_transformers)
    df_chk = pipe.run(df)
    df_exp = df.unique()
    pl_assert_equal(df_chk.sort("a"), df_exp.sort("a"))


def test_pipeline_keyword_as_pipeline():
    """Test loading a pipeline where the pipeline value is a keyword request dict."""
    df_input = pl.DataFrame({"a": [1, 2, 3]})
    df_stored = pl.DataFrame({"a": [10, 20]})

    from nebula.storage import nebula_storage as ns

    ns.set("my_df", df_stored)

    pipe = load_pipeline({"pipeline": {"from_store": "my_df"}})
    df_chk = pipe.run(df_input)
    pl_assert_equal(df_chk, df_stored)


class TestExtraFunctionsForwarding:
    """'extra_functions' must reach every slot that accepts a callable.

    'interleaved', 'split_apply_after_splitting' and 'split_apply_before_appending'
    used to be parsed without the registry, so a named 'function:' step there
    failed with a misleading "Available extra_functions: []".
    """

    @staticmethod
    def _counting_func():
        """Return (callable, calls list) where the callable is a pass-through."""
        calls = []

        def _fn(df):
            calls.append(1)
            return df

        return _fn, calls

    def test_named_function_in_interleaved(self):
        """A registered function runs between each step of the pipeline."""
        fn, calls = self._counting_func()
        pipe = load_pipeline(
            {
                "pipeline": [{"transformer": "AssertNotEmpty"}, {"transformer": "AssertNotEmpty"}],
                "interleaved": [{"function": "my_logger"}],
            },
            extra_functions={"my_logger": fn},
        )
        pipe.run(pd.DataFrame({"a": [1, 2]}))

        # Two steps, no prepend/append -> exactly one gap between them.
        assert len(calls) == 1

    @pytest.mark.parametrize("slot", ["split_apply_after_splitting", "split_apply_before_appending"])
    def test_named_function_in_split_apply_slots(self, slot: str):
        """A registered function runs once per split in both split-apply slots."""
        fn, calls = self._counting_func()

        def _split(df):
            mask = df["idx"] < 2
            return {"low": df[mask].copy(), "high": df[~mask].copy()}

        pipe = load_pipeline(
            {
                "pipeline": {
                    "low": [{"transformer": "AssertNotEmpty"}],
                    "high": [{"transformer": "AssertNotEmpty"}],
                },
                "split_function": "my_split",
                slot: [{"function": "my_logger"}],
            },
            extra_functions={"my_split": _split, "my_logger": fn},
        )
        pipe.run(pd.DataFrame({"idx": np.arange(4)}))

        assert len(calls) == 2, f"{slot} should fire once per split"

    def test_unknown_function_in_interleaved_lists_the_registry(self):
        """The error must name the registered functions, not an empty list."""
        fn, _ = self._counting_func()
        with pytest.raises(NameError, match="my_logger"):
            load_pipeline(
                {
                    "pipeline": [{"transformer": "AssertNotEmpty"}],
                    "interleaved": [{"function": "typo_logger"}],
                },
                extra_functions={"my_logger": fn},
            )


def test_apply_to_rows_otherwise():
    index = np.arange(10)
    df = pl.DataFrame({"idx": index})

    main_pipe = [
        {
            "transformer": "AddLiterals",
            "params": {"data": [{"value": "matched", "alias": "c1"}]},
        }
    ]
    otherwise = {
        "transformer": "AddLiterals",
        "params": {"data": [{"value": "not_matched", "alias": "c1"}]},
    }
    pipe = load_pipeline(
        {
            "pipeline": main_pipe,
            "apply_to_rows": {
                "input_col": "idx",
                "operator": "gt",
                "value": 5,
            },
            "otherwise": otherwise,
        }
    )
    df_chk = pipe.run(df)

    ar_exp = np.where(index > 5, "matched", "not_matched")
    df_exp = pl.DataFrame({"idx": index, "c1": ar_exp})
    pl_assert_equal(df_chk, df_exp, sort=["idx"])
