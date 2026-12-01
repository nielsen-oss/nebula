"""Test fixtures."""

import os
import sys

import duckdb
import pytest

from nebula.backend_util import HAS_SPARK

# PySpark is optional: without it, behave as if TESTS_NO_SPARK was set.
# This runs before any test module is imported, so 'constants.TEST_BACKENDS'
# and every 'skipif(TESTS_NO_SPARK)' marker pick it up.
if not HAS_SPARK:
    os.environ["TESTS_NO_SPARK"] = "true"

# Spark-only modules: don't even collect them when Spark tests are disabled.
collect_ignore: list[str] = []
if os.environ.get("TESTS_NO_SPARK"):
    collect_ignore += [
        "test_spark_util.py",
        "test_spark_udfs.py",
        "test_transformers/test_spark_transformers.py",
    ]


@pytest.fixture(scope="session", name="data_path")
def data_path() -> str:
    """Fixture to provide a base data path."""
    return os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture(scope="session", name="spark")
def start_spark():
    """Init Spark if ee requested.

    If 'TESTS_NO_SPARK' exists as an env variable, skip this fixture and
    do not execute any test related to spark.
    """
    if os.environ.get("TESTS_NO_SPARK"):
        yield None
        return

    venv_python = sys.executable
    os.environ["PYSPARK_PYTHON"] = venv_python
    os.environ["PYSPARK_DRIVER_PYTHON"] = venv_python

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.config("spark.executor.memory", "4G")
        .config("spark.executor.cores", "2")
        .config("spark.driver.memory", "4G")
        .config("spark.sql.shuffle.partitions", 10)
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    yield spark
    spark.stop()


@pytest.fixture(scope="session", name="duckdb_con")
def start_duckdb():
    con = duckdb.connect()
    yield con
    con.close()
