import asyncio
import json
import sys

import pytest
from tinker_cookbook.renderers.base import ToolCall

from elt_bench_rl.env import make_message_env
from elt_bench_rl.local_task import LocalDuckDBELTTask


def make_tool_call(call_id: str, name: str, args: dict) -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)),
    )


def test_full_solution_gets_reward_1():
    async def run():
        env, workdir = make_message_env(LocalDuckDBELTTask(), max_turns=6)
        msgs = await env.initial_observation()
        assert len(msgs) == 2

        solve_script = """
import duckdb
c = duckdb.connect("warehouse.duckdb")
c.execute("CREATE TABLE raw_customers AS SELECT * FROM read_csv_auto('data/customers.csv')")
c.execute("CREATE TABLE raw_orders AS SELECT * FROM read_csv_auto('data/orders.csv')")
c.execute('''
    CREATE TABLE customer_spend AS
    SELECT c.customer_id, c.customer_name, SUM(o.amount) AS total_spend
    FROM raw_customers c
    JOIN raw_orders o ON c.customer_id = o.customer_id
    WHERE o.status = 'completed'
    GROUP BY 1, 2
    ORDER BY 1
''')
"""
        # Turn 1: agent writes a Python script
        res1 = await env.step({
            "role": "assistant",
            "content": "Writing ETL script.",
            "tool_calls": [
                make_tool_call("c1", "write_file", {"path": "solve.py", "content": solve_script})
            ],
        })
        assert not res1.episode_done
        assert res1.reward == 0.0

        # Turn 2: agent executes the script
        res2 = await env.step({
            "role": "assistant",
            "content": "Running ETL script.",
            "tool_calls": [
                make_tool_call("c2", "run_bash", {"command": f"{sys.executable} solve.py"})
            ],
        })
        assert not res2.episode_done
        assert res2.reward == 0.0

        # Turn 3: agent stops (no tool calls) -> triggers grading + cleanup
        res3 = await env.step({
            "role": "assistant",
            "content": "Pipeline complete and verified.",
        })
        assert res3.episode_done
        assert res3.reward == pytest.approx(1.0)
        assert res3.metrics["stage1_passed"] == 1.0
        assert res3.metrics["stage2_passed"] == 1.0
        assert not workdir.exists()

    asyncio.run(run())


def test_stage1_only_gets_partial_reward():
    async def run():
        env, workdir = make_message_env(LocalDuckDBELTTask(), max_turns=4)
        await env.initial_observation()

        stage1_script = """
import duckdb
c = duckdb.connect("warehouse.duckdb")
c.execute("CREATE TABLE raw_customers AS SELECT * FROM read_csv_auto('data/customers.csv')")
c.execute("CREATE TABLE raw_orders AS SELECT * FROM read_csv_auto('data/orders.csv')")
"""
        await env.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                make_tool_call("c1", "write_file", {"path": "load.py", "content": stage1_script})
            ],
        })
        await env.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                make_tool_call("c2", "run_bash", {"command": f"{sys.executable} load.py"})
            ],
        })
        res = await env.step({"role": "assistant", "content": "Loaded raw tables."})

        assert res.episode_done
        assert res.reward == pytest.approx(0.3)
        assert res.metrics["stage1_passed"] == 1.0
        assert res.metrics["stage2_passed"] == 0.0
        assert not workdir.exists()

    asyncio.run(run())


def test_sandbox_escape_blocked_and_zero_reward():
    async def run():
        env, workdir = make_message_env(LocalDuckDBELTTask(), max_turns=4)
        await env.initial_observation()

        res1 = await env.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                make_tool_call("c1", "read_file", {"path": "../secret.txt"})
            ],
        })
        assert not res1.episode_done
        assert "escapes workspace" in str(res1.logs.get("tool_result_0", ""))

        res2 = await env.step({"role": "assistant", "content": "Giving up."})
        assert res2.episode_done
        assert res2.reward == pytest.approx(0.0)
        assert not workdir.exists()

    asyncio.run(run())
