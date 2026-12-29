from pathlib import Path
import pytest
import yaml

from elt_bench_rl.destinations import (
    SnowflakeDestination,
    get_destination_adapter,
    register_destination,
)
from elt_bench_rl.elt_task import (
    OfficialELTBenchTask,
    parse_stage1_log,
    parse_stage2_results,
)


def test_parse_stage1_log_full_partial_and_empty():
    full_log = "Success: books schema and tables verified. Success tables: ['a', 'b', 'c', 'd']\n"
    assert parse_stage1_log(full_log, 4) == (1.0, 4)

    partial_log = (
        "books.c has 0 rows, expected 10 rows\n"
        "Error: books Successful table: ['a', 'b']  Not_found_table: ['d'], Incorrect_size_tables: ['c']\n"
    )
    assert parse_stage1_log(partial_log, 4) == (0.5, 2)

    empty_log = "Skipped: books schema not found in ELT_RL_TEST\n"
    assert parse_stage1_log(empty_log, 4) == (0.0, 0)


def test_parse_stage2_results():
    s2 = {
        "books": {
            "publishers": {"status": "ok", "match": True},
            "customers": {"status": "ok", "match": False},
            "authors": {"status": "error", "error": "missing table"},
        }
    }
    score, matched = parse_stage2_results(s2, "books", 3)
    assert matched == 1
    assert score == pytest.approx(1 / 3)


def test_snowflake_destination_rewrite_config(tmp_path: Path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"snowflake": {"config": {"database": "books", "schema": "AIRBYTE_SCHEMA"}}}),
        encoding="utf-8",
    )
    task = OfficialELTBenchTask("books", elt_bench_dir=tmp_path, destination="snowflake")
    task.destination.rewrite_config(cfg_path, task.run_database, task.run_schema)

    updated = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert updated["snowflake"]["config"]["database"] == task.run_database
    assert updated["snowflake"]["config"]["schema"] == "books"


def test_destination_registry_extensibility(tmp_path: Path):
    class DummyWarehouse(SnowflakeDestination):
        name = "dummy_wh"
        inputs_subdir = "inputs_dummy"
        gt_subdir = "gt_dummy"
        credential_filename = "dummy_credential.json"

    register_destination("dummy_wh", DummyWarehouse)
    adapter = get_destination_adapter("dummy_wh")
    assert adapter.name == "dummy_wh"

    task = OfficialELTBenchTask("books", elt_bench_dir=tmp_path, destination="dummy_wh")
    assert task.input_dir == tmp_path / "inputs_dummy" / "books"
    assert task.gt_dir == tmp_path / "ground_truth" / "gt_dummy"
