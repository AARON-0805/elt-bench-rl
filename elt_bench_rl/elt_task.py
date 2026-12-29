import ast
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from elt_bench_rl.destinations import DestinationAdapter, get_destination_adapter
from elt_bench_rl.tools import DockerWorkspaceToolbox


def _default_elt_bench_dir() -> Path:
    env_dir = os.environ.get("ELT_BENCH_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "ELT-Bench").resolve()


def parse_stage1_log(log_text: str, total_expected_tables: int) -> tuple[float, int]:
    """Parse ELT-Bench Stage 1 results.log and return (score_0_to_1, matched_count)."""
    if total_expected_tables <= 0 or not log_text.strip():
        return 0.0, 0

    match = re.search(r"Success(?:ful)? tables?:\s*(\[[^\]]*\])", log_text)
    if not match:
        return 0.0, 0

    try:
        tables = ast.literal_eval(match.group(1))
        matched = len(tables) if isinstance(tables, list) else 0
    except Exception:
        matched = 0

    score = min(1.0, matched / total_expected_tables)
    return score, matched


def parse_stage2_results(
    stage2_data: dict[str, Any], task_name: str, total_expected_models: int
) -> tuple[float, int]:
    """Parse ELT-Bench Stage 2 stage2.json and return (score_0_to_1, matched_count)."""
    if total_expected_models <= 0 or task_name not in stage2_data:
        return 0.0, 0

    task_results = stage2_data[task_name]
    if not isinstance(task_results, dict):
        return 0.0, 0

    matched = sum(
        1
        for entry in task_results.values()
        if isinstance(entry, dict)
        and entry.get("status") == "ok"
        and entry.get("match") is True
    )
    score = min(1.0, matched / total_expected_models)
    return score, matched


class OfficialELTBenchTask:
    """Runs one official ELT-Bench task via a pluggable DestinationAdapter + Docker sandbox."""

    def __init__(
        self,
        task_name: str,
        elt_bench_dir: str | Path | None = None,
        *,
        destination: str | DestinationAdapter = "snowflake",
        docker_image: str = "elt-swe",
        networks: tuple[str, ...] = ("elt-docker_elt_network", "kind"),
        drop_db_on_cleanup: bool = True,
        keep_eval_artifacts: bool = False,
    ):
        self.task_name = task_name
        self.destination: DestinationAdapter = (
            get_destination_adapter(destination)
            if isinstance(destination, str)
            else destination
        )
        self.task_id = f"elt_{self.destination.name}_{task_name}"
        self.elt_bench_dir = (
            Path(elt_bench_dir).expanduser().resolve()
            if elt_bench_dir
            else _default_elt_bench_dir()
        )
        self.docker_image = docker_image
        self.networks = networks
        self.drop_db_on_cleanup = drop_db_on_cleanup
        self.keep_eval_artifacts = keep_eval_artifacts

        self.run_id = f"rl_{task_name}_{uuid.uuid4().hex[:8]}"
        self.run_database, self.run_schema = self.destination.make_run_namespace(
            task_name, self.run_id
        )

        self.input_dir = self.elt_bench_dir / self.destination.inputs_subdir / task_name
        self.credential_path = (
            self.elt_bench_dir
            / "setup"
            / "destination"
            / self.destination.credential_filename
        )
        self.eval_dir = self.elt_bench_dir / "evaluation"
        self.table_json_path = self.eval_dir / "table.json"
        self.gt_dir = self.elt_bench_dir / "ground_truth" / self.destination.gt_subdir

    @property
    def prompt(self) -> str:
        dest_notes = self.destination.prompt_details(
            self.task_name, self.run_database, self.run_schema
        )
        return (
            f"You are completing the official ELT-Bench task `{self.task_name}`.\n"
            f"{dest_notes}\n"
            "Your working directory inside bash is `/workspace` (and `read_file` / `write_file` "
            "paths are relative to `/workspace`).\n\n"
            "Key files in your workspace:\n"
            "- `config.yaml`: Exact credentials, source tables, Airbyte IDs, and target warehouse namespace.\n"
            "- `data_model.yaml`: Required final dbt models and exact column specifications.\n"
            "- `elt/main.tf`: Starting Terraform file for Airbyte setup.\n"
            "- `documentation/`: Reference docs for Airbyte Terraform resources and sync triggers.\n\n"
            "Complete both stages:\n"
            "Stage 1 (Extract & Load):\n"
            "1. Configure the Airbyte provider, all sources, the destination, and connections in "
            "`elt/main.tf` using the real values from `config.yaml` (never copy placeholders from `documentation/`).\n"
            "2. Run `terraform init` and `terraform apply -auto-approve` inside `/workspace/elt`.\n"
            "3. Trigger Airbyte sync jobs for every connection via the Airbyte API and wait until "
            "all raw source tables are loaded.\n\n"
            "Stage 2 (Transform with dbt):\n"
            "1. Initialize and configure a dbt project targeting the warehouse namespace in `config.yaml` "
            "(remove any default example models).\n"
            "2. Implement and run every model specified in `data_model.yaml`.\n"
            "3. Verify your final tables and row counts before giving your final response."
        )

    def setup(self, workdir: Path) -> None:
        if not self.input_dir.is_dir():
            raise FileNotFoundError(f"Task input dir not found: {self.input_dir}")
        if not self.credential_path.is_file():
            raise FileNotFoundError(
                f"Warehouse credential file not found: {self.credential_path}"
            )

        shutil.copytree(self.input_dir, workdir, dirs_exist_ok=True)
        # Keep host-side admin credential files out of the agent sandbox
        for cred_file in workdir.glob("*_credential.json"):
            cred_file.unlink(missing_ok=True)

        self.destination.rewrite_config(
            workdir / "config.yaml", self.run_database, self.run_schema
        )
        self.destination.prepare_namespace(
            self.elt_bench_dir, workdir, self.credential_path
        )

    def make_toolbox(
        self, workdir: Path, timeout_sec: int = 120
    ) -> DockerWorkspaceToolbox:
        return DockerWorkspaceToolbox(
            workdir=workdir,
            image=self.docker_image,
            networks=self.networks,
            timeout_sec=max(timeout_sec, 120),
        )

    def grade(self, workdir: Path) -> tuple[float, dict[str, Any]]:
        metrics: dict[str, Any] = {
            "stage1_score": 0.0,
            "stage2_score": 0.0,
            "stage1_matched_tables": 0.0,
            "stage2_matched_models": 0.0,
        }

        table_list = json.loads(self.table_json_path.read_text(encoding="utf-8"))
        expected_stage1 = len(table_list.get(self.task_name, {}))
        gt_task_dir = self.gt_dir / self.task_name
        expected_stage2 = (
            len(list(gt_task_dir.glob("*.csv"))) if gt_task_dir.is_dir() else 0
        )

        eval_folder = self.run_id
        eval_out_dir = self.eval_dir / "agent_results" / eval_folder

        cmd = [
            sys.executable,
            str(self.eval_dir / "eva.py"),
            "--folder",
            eval_folder,
            "--db-type",
            self.destination.name,
            "--database",
            self.run_database,
            "--credential",
            str(self.credential_path),
            "--table-json",
            str(self.table_json_path),
            "--gt-folder",
            str(self.gt_dir),
            "--only",
            self.task_name,
            "--stage",
            "all",
        ]

        try:
            proc = subprocess.run(
                cmd,
                cwd=self.eval_dir,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0:
                metrics["eval_error"] = (proc.stderr or proc.stdout)[-1000:]
                return 0.0, metrics

            results_log = eval_out_dir / "results.log"
            if results_log.is_file():
                s1_score, s1_matched = parse_stage1_log(
                    results_log.read_text(encoding="utf-8"), expected_stage1
                )
                metrics["stage1_score"] = s1_score
                metrics["stage1_matched_tables"] = float(s1_matched)

            stage2_json = eval_out_dir / "stage2.json"
            if stage2_json.is_file():
                s2_data = json.loads(stage2_json.read_text(encoding="utf-8"))
                s2_score, s2_matched = parse_stage2_results(
                    s2_data, self.task_name, expected_stage2
                )
                metrics["stage2_score"] = s2_score
                metrics["stage2_matched_models"] = float(s2_matched)
        except Exception as e:
            metrics["eval_error"] = str(e)
            return 0.0, metrics
        finally:
            if not self.keep_eval_artifacts:
                shutil.rmtree(eval_out_dir, ignore_errors=True)

        reward = 0.3 * metrics["stage1_score"] + 0.7 * metrics["stage2_score"]
        return reward, metrics

    def cleanup(self, workdir: Path) -> None:
        if not self.drop_db_on_cleanup:
            return
        self.destination.cleanup_namespace(
            self.run_database, self.run_schema, self.credential_path
        )
