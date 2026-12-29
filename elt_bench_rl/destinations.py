import json
import sys
from pathlib import Path
from typing import Protocol

import yaml


class DestinationAdapter(Protocol):
    """Warehouse-specific adapter so new destinations plug in without rewriting the RL env."""

    name: str
    inputs_subdir: str
    gt_subdir: str
    credential_filename: str

    def make_run_namespace(self, task_name: str, run_id: str) -> tuple[str, str]:
        """Return isolated (database, schema) identifiers for one rollout."""
        ...

    def rewrite_config(self, config_path: Path, database: str, schema: str) -> None:
        """Update the task's config.yaml with this rollout's isolated warehouse namespace."""
        ...

    def prepare_namespace(
        self, elt_bench_dir: Path, workdir: Path, credential_path: Path
    ) -> None:
        """Provision a clean warehouse namespace before the episode begins."""
        ...

    def cleanup_namespace(
        self, database: str, schema: str, credential_path: Path
    ) -> None:
        """Tear down the temporary warehouse namespace after grading."""
        ...

    def prompt_details(self, task_name: str, database: str, schema: str) -> str:
        """Return destination-specific instructions appended to the task prompt."""
        ...


class SnowflakeDestination:
    """Snowflake implementation of DestinationAdapter for official ELT-Bench tasks."""

    name = "snowflake"
    inputs_subdir = "inputs"
    gt_subdir = "gt_snowflake"
    credential_filename = "snowflake_credential.json"

    def make_run_namespace(self, task_name: str, run_id: str) -> tuple[str, str]:
        return f"ELT_{run_id}".upper(), task_name

    def rewrite_config(self, config_path: Path, database: str, schema: str) -> None:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        sf_cfg = data.setdefault("snowflake", {}).setdefault("config", {})
        sf_cfg["database"] = database
        sf_cfg["schema"] = schema
        config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    def prepare_namespace(
        self, elt_bench_dir: Path, workdir: Path, credential_path: Path
    ) -> None:
        elt_bench_str = str(elt_bench_dir)
        if elt_bench_str not in sys.path:
            sys.path.insert(0, elt_bench_str)

        from agents.common.warehouse import prepare_destination

        prepare_destination(
            destination=self.name,
            task_input_dir=workdir,
            credential_path=credential_path,
        )

    def cleanup_namespace(
        self, database: str, schema: str, credential_path: Path
    ) -> None:
        try:
            import snowflake.connector

            cred = json.loads(credential_path.read_text(encoding="utf-8"))
            conn_args = {
                "account": cred["account"],
                "user": cred.get("user") or cred.get("username"),
                "password": cred["password"],
            }
            if cred.get("warehouse"):
                conn_args["warehouse"] = cred["warehouse"]
            if cred.get("role"):
                conn_args["role"] = cred["role"]

            with snowflake.connector.connect(**conn_args) as conn:
                with conn.cursor() as cur:
                    cur.execute(f'DROP DATABASE IF EXISTS "{database}"')
        except Exception:
            pass

    def prompt_details(self, task_name: str, database: str, schema: str) -> str:
        return (
            f"Target warehouse: Snowflake (database `{database}`, schema `{schema}`).\n"
            "Configure the Airbyte Snowflake destination and dbt Snowflake profile using "
            "the exact values in `config.yaml`."
        )


DESTINATION_REGISTRY: dict[str, type[DestinationAdapter]] = {
    "snowflake": SnowflakeDestination,
}


def register_destination(name: str, adapter_cls: type[DestinationAdapter]) -> None:
    """Register an additional warehouse adapter (e.g., databricks, redshift)."""
    DESTINATION_REGISTRY[name.lower()] = adapter_cls


def get_destination_adapter(name: str) -> DestinationAdapter:
    key = name.lower()
    if key not in DESTINATION_REGISTRY:
        supported = ", ".join(sorted(DESTINATION_REGISTRY))
        raise ValueError(
            f"Unsupported destination '{name}'. Registered destinations: {supported}"
        )
    return DESTINATION_REGISTRY[key]()
