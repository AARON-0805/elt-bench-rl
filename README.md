# elt-bench-rl

Multi-turn reinforcement learning environment and training harness for training language models to solve [ELT-Bench](https://github.com/HKUSTDial/ELT-Bench) data engineering tasks end to end using [`tinker-cookbook`](https://github.com/thinking-machines-lab/tinker-cookbook).

## What This Repo Does

`elt-bench-rl` wraps end-to-end ELT (Extract, Load, Transform) pipelines as interactive RL episodes:

1. **Workspace & Warehouse Provisioning:** Spins up an isolated temporary workspace (and, for official tasks, an ephemeral `elt-swe` Docker container and a unique per-rollout warehouse database so parallel GRPO rollouts never collide).
2. **Multi-Turn Tool Execution:** Gives the policy `run_bash`, `read_file`, and `write_file` tools with path sandboxing, command timeouts, and output truncation so the model can inspect `config.yaml` and `data_model.yaml`, configure Airbyte/Terraform pipelines, build dbt models, and debug from live stdout/stderr.
3. **Execution-Derived Grading:** Grades the resulting warehouse state via execution (embedded DuckDB queries locally, or official `ELT-Bench/evaluation/eva.py` for cloud warehouses) and returns a shaped reward:
   - `0.3 * stage1_score + 0.7 * stage2_score` (raw table extraction/load verification + transformed model ground-truth match).
4. **Tinker RL Integration:** Provides pickle-safe `EnvGroupBuilder`, `RLDataset`, `RLDatasetBuilder`, and a CLI entrypoint (`elt_bench_rl.train`) ready for `tinker_cookbook.rl.train.main`.
5. **Pluggable Warehouse Support:** Isolates warehouse-specific behavior behind a `DestinationAdapter` registry (`SnowflakeDestination` included) so Databricks, Redshift, or other destinations can be added without modifying the core RL environment.

## Repository Structure

```text
elt_bench_rl/
├── tools.py          # WorkspaceToolbox (local sandbox) & DockerWorkspaceToolbox (elt-swe)
├── env.py            # ELTTask protocol, Tinker @tool wrappers, and tool-schema injection
├── local_task.py     # Credential-free DuckDB ELT task for fast local integration testing & RL
├── destinations.py   # Pluggable DestinationAdapter protocol + SnowflakeDestination registry
├── elt_task.py       # Official ELT-Bench task runner (isolated namespace + eva.py grading)
├── dataset.py        # Pickle-safe ELTEnvGroupBuilder, ELTRLDataset, and ELTRLDatasetBuilder
└── train.py          # CLI wrapper for Tinker RL optimization runs (local or official tasks)
tests/
├── test_local_env.py # End-to-end DuckDB rollout tests (full, partial, sandbox escape)
├── test_dataset.py   # Dataset batching, picklability, and tool-schema injection tests
├── test_elt_task.py  # Stage 1/2 grader log parsers and DestinationAdapter extensibility tests
└── test_train.py     # Training config builder tests
```

## Setup & Prerequisites

- **Python 3.11+** with `tinker-cookbook` installed in the active environment.
- **Install this package (editable):**
  ```bash
  pip install -e .
  ```
- **For official ELT-Bench tasks only** (not required for credential-free local tests):
  - `ELT-Bench` cloned as a sibling directory (`../ELT-Bench`) or configured via `export ELT_BENCH_DIR=/path/to/ELT-Bench`.
  - Docker image `elt-swe` built from `ELT-Bench`:
    ```bash
    docker build -t elt-swe ../ELT-Bench/agents/SWE-agent/docker/elt-swe
    ```
  - Running ELT-Bench source containers (`elt-docker_elt_network`) and Airbyte (`kind` network).
  - Warehouse credentials at `$ELT_BENCH_DIR/setup/destination/snowflake_credential.json` with `AIRBYTE_ROLE`, `AIRBYTE_USER`, and `AIRBYTE_WAREHOUSE` provisioned in Snowflake.
- **For live Tinker RL training:**
  ```bash
  export TINKER_API_KEY="tml-..."
  ```

## Usage & Verification

### 1. Credential-Free Local Integration Tests

Verify multi-turn execution, DuckDB Stage 1/2 rewards (`1.0`, `0.3`, `0.0`), path-traversal blocking, dataset picklability, tool-schema injection, and destination extensibility with zero external credentials:

```bash
pytest -v
```

Validate Tinker training config resolution offline:

```bash
python3 -m elt_bench_rl.train --task-kind local --dry-run
python3 -m elt_bench_rl.train --task-kind elt_bench --destination snowflake --tasks books --dry-run
```

### 2. Credentialed Rollout on Official ELT-Bench (`books` / Snowflake)

Runs a full isolated lifecycle (Snowflake database provisioning, `elt-swe` container startup, workspace command execution, official `eva.py` grading, and full teardown):

```bash
python3 - << 'EOF'
import asyncio, json
from tinker_cookbook.renderers.base import ToolCall
from elt_bench_rl.elt_task import OfficialELTBenchTask
from elt_bench_rl.env import make_message_env

async def smoke():
    task = OfficialELTBenchTask("books", destination="snowflake")
    env, workdir = make_message_env(task, max_turns=3, timeout_sec=120)
    await env.initial_observation()
    res1 = await env.step({
        "role": "assistant",
        "content": "Inspecting workspace.",
        "tool_calls": [
            ToolCall(
                id="c1",
                function=ToolCall.FunctionBody(
                    name="run_bash",
                    arguments=json.dumps({"command": "ls -la && grep -A 6 'snowflake:' config.yaml"}),
                ),
            )
        ],
    })
    print(res1.logs.get("tool_result_0"))
    res2 = await env.step({"role": "assistant", "content": "Done."})
    print("Done:", res2.episode_done, "Reward:", res2.reward, "Metrics:", res2.metrics)
    print("Workdir cleaned up:", not workdir.exists())

asyncio.run(smoke())
EOF
```

### 3. Live Tinker RL Optimization Steps

**Local DuckDB task (fast 1-step RL verification):**

```bash
python3 -m elt_bench_rl.train \
  --task-kind local \
  --model-name Qwen/Qwen3.5-4B \
  --group-size 2 \
  --max-turns 6 \
  --max-tokens 2048 \
  --max-steps 1
```

**Official ELT-Bench task (Snowflake `books`):**

```bash
python3 -m elt_bench_rl.train \
  --task-kind elt_bench \
  --destination snowflake \
  --tasks books \
  --model-name Qwen/Qwen3.5-4B \
  --group-size 2 \
  --max-turns 5 \
  --max-tokens 2048 \
  --timeout-sec 180 \
  --max-steps 1
```

## Extending to Other Data Warehouses

To add another warehouse (such as Databricks or Redshift) without rewriting the RL environment:

1. Implement the `DestinationAdapter` protocol in `elt_bench_rl/destinations.py` (`make_run_namespace`, `rewrite_config`, `prepare_namespace`, `cleanup_namespace`, `prompt_details`).
2. Register the adapter via `register_destination("<name>", YourDestinationAdapter)`.
3. Run training with `--destination <name>`.