"""Transformers for debugging."""

from nebula.base import Transformer
from nebula.logger import logger

__all__ = [
    "PrintSchema",
]


class PrintSchema(Transformer):
    """Print out the data types of the dataframe."""

    @staticmethod
    def _transform_nw(df_nw):
        # collect_schema() resolves a LazyFrame's schema without the
        # PerformanceWarning raised by `.schema`. PrintSchema is meant to be
        # used as an interleaved step between *every* step, so on a lazy
        # backend `.schema` would flood the log with the very noise the
        # transformer exists to cut through.
        for k, v in df_nw.collect_schema().items():
            logger.info(f"{k}: {v}")
        return df_nw
