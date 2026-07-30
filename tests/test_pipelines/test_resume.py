"""Test 'resume_from' — restarting a pipeline part-way through.

Regression coverage for a defect where the resume check was applied to the
root SequenceNode. Its ID never equals 'resume_from', so the whole tree was
skipped and run() returned the input DataFrame unchanged while logging a
successful run.
"""

import polars as pl
import pytest

from nebula import TransformerPipeline
from nebula.transformers import AddLiterals

from ..auxiliaries import pl_assert_equal


@pytest.fixture(name="df_input")
def _df_input() -> pl.DataFrame:
    return pl.DataFrame({"idx": [0, 1, 2, 3]})


@pytest.fixture(name="pipe")
def _pipe() -> TransformerPipeline:
    """Three steps, each adding a distinguishable column."""
    return TransformerPipeline(
        [AddLiterals(data=[{"alias": f"s{i}", "value": i}]) for i in (1, 2, 3)],
    )


def _step_ids(pipe: TransformerPipeline) -> list[str]:
    return [i for i in pipe.get_node_ids() if i.startswith("AddLiterals")]


class TestResumeFrom:
    """Resuming must actually execute the remaining steps."""

    def test_baseline_runs_every_step(self, pipe, df_input):
        df_out = pipe.run(df_input)
        assert list(df_out.columns) == ["idx", "s1", "s2", "s3"]

    @pytest.mark.parametrize("start", [0, 1, 2])
    def test_resume_executes_from_that_step_onwards(self, pipe, df_input, start: int):
        """Steps before the resume point are skipped; the rest all run."""
        step_ids = _step_ids(pipe)
        df_out = pipe.run(df_input, resume_from=step_ids[start])

        expected = ["idx"] + [f"s{i}" for i in range(start + 1, 4)]
        assert list(df_out.columns) == expected

    def test_resume_from_last_step_runs_only_it(self, pipe, df_input):
        """The narrowest case: exactly one step must still execute."""
        df_out = pipe.run(df_input, resume_from=_step_ids(pipe)[-1])

        pl_assert_equal(df_out, df_input.with_columns(s3=pl.lit(3, dtype=pl.Int32)))

    def test_resume_from_root_sequence_runs_everything(self, pipe, df_input):
        """Naming a container means 'resume at the start of it', not 'skip it'."""
        root = pipe.get_node_ids()[0]
        assert root.startswith("seq_")

        df_out = pipe.run(df_input, resume_from=root)
        assert list(df_out.columns) == ["idx", "s1", "s2", "s3"]

    def test_unknown_id_raises_instead_of_silently_doing_nothing(self, pipe, df_input):
        """The original defect returned the input unchanged and reported success."""
        with pytest.raises(ValueError, match="does not match any node"):
            pipe.run(df_input, resume_from="no_such_node@42")

    def test_error_message_lists_the_valid_ids(self, pipe, df_input):
        """The message must be actionable without a second round-trip."""
        with pytest.raises(ValueError) as exc_info:
            pipe.run(df_input, resume_from="no_such_node@42")

        for node_id in _step_ids(pipe):
            assert node_id in str(exc_info.value)


class TestResumeFromAroundAFork:
    """Forks are atomic for resume purposes."""

    @staticmethod
    @pytest.fixture(name="fork_pipe")
    def _fork_pipe() -> TransformerPipeline:
        return TransformerPipeline(
            [AddLiterals(data=[{"alias": "m", "value": 1}])],
            apply_to_rows={"input_col": "idx", "operator": "gt", "value": 1},
            otherwise=[AddLiterals(data=[{"alias": "m", "value": 2}])],
        )

    def test_resume_from_the_fork_runs_the_whole_fork(self, fork_pipe, df_input):
        fork_id = next(i for i in fork_pipe.get_node_ids() if i.startswith("fork_"))
        df_out = fork_pipe.run(df_input, resume_from=fork_id)

        assert "m" in df_out.columns
        assert df_out.height == df_input.height

    def test_resume_after_the_fork_skips_it(self, fork_pipe, df_input):
        merge_id = next(i for i in fork_pipe.get_node_ids() if i.startswith("merge_"))
        df_out = fork_pipe.run(df_input, resume_from=merge_id)

        assert "m" not in df_out.columns

    @pytest.mark.parametrize("locator", ["branches", "otherwise"])
    def test_resume_into_a_fork_interior_is_rejected(self, fork_pipe, df_input, locator: str):
        """These IDs are printed by show(add_ids=True), so they must be answered for."""
        interior_id = next(i for i in fork_pipe.get_node_ids() if f".{locator}." in i)

        with pytest.raises(ValueError, match="inside a 'apply_to_rows' fork"):
            fork_pipe.run(df_input, resume_from=interior_id)


class TestForkInteriorIsReachable:
    """ForkNode.walk() must descend into branches and 'otherwise'.

    Otherwise show(add_ids=True) prints IDs that find_node() cannot resolve.
    """

    @staticmethod
    @pytest.fixture(name="fork_pipe")
    def _fork_pipe() -> TransformerPipeline:
        return TransformerPipeline(
            [AddLiterals(data=[{"alias": "m", "value": 1}])],
            apply_to_rows={"input_col": "idx", "operator": "gt", "value": 1},
            otherwise=[AddLiterals(data=[{"alias": "m", "value": 2}])],
        )

    def test_every_printed_id_resolves(self, fork_pipe):
        node_ids = fork_pipe.get_node_ids()

        interior = [i for i in node_ids if ".branches." in i or ".otherwise." in i]
        assert interior, "fixture no longer produces fork-interior nodes"

        for node_id in node_ids:
            assert fork_pipe.find_node(node_id) is not None, node_id

    def test_transformation_count_is_not_double_counted(self, fork_pipe):
        """The printed header counts each transformer inside a fork exactly once."""
        header = fork_pipe.to_string().splitlines()[0]
        assert "(2 transformations)" in header, header
