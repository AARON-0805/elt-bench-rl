import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Protocol

from tinker_cookbook.renderers.base import Renderer
from tinker_cookbook.rl.types import Env
from tinker_cookbook.tool_use import (
    AgentToolMessageEnv,
    ToolResult,
    build_agent_tool_env,
    simple_tool_result,
    tool,
)

from elt_bench_rl.tools import WorkspaceToolbox


SYSTEM_PROMPT = (
    "You are an autonomous data engineer completing an ELT task.\n"
    "Use the provided tools (`run_bash`, `read_file`, `write_file`) to inspect files, "
    "build the pipeline, and verify the output tables.\n"
    "When you have verified everything is complete, respond with a brief final summary "
    "and do not call any more tools."
)


class ELTTask(Protocol):
    """Common interface shared by the local DuckDB task and real ELT-Bench tasks."""

    task_id: str

    @property
    def prompt(self) -> str: ...

    def setup(self, workdir: Path) -> None: ...

    def grade(self, workdir: Path) -> tuple[float, dict]: ...


class ELTAgentTools:
    """Exposes WorkspaceToolbox methods as Tinker @tool functions."""

    def __init__(self, toolbox: WorkspaceToolbox):
        self.toolbox = toolbox

    @tool
    async def run_bash(
        self,
        command: Annotated[str, "Shell command to run inside the task workspace."],
    ) -> ToolResult:
        """Run a bash command in the task workspace and return exit code, stdout, and stderr."""
        output = await asyncio.to_thread(self.toolbox.run_bash, command)
        return simple_tool_result(output)

    @tool
    async def read_file(
        self,
        path: Annotated[str, "Relative file path inside the task workspace."],
    ) -> ToolResult:
        """Read the contents of a file inside the task workspace."""
        output = await asyncio.to_thread(self.toolbox.read_file, path)
        return simple_tool_result(output)

    @tool
    async def write_file(
        self,
        path: Annotated[str, "Relative file path inside the task workspace."],
        content: Annotated[str, "Full text content to write to the file."],
    ) -> ToolResult:
        """Write text content to a file inside the task workspace."""
        output = await asyncio.to_thread(self.toolbox.write_file, path, content)
        return simple_tool_result(output)


def _build_env_parts(
    task: ELTTask,
    *,
    timeout_sec: int = 30,
    cleanup_on_grade: bool = True,
):
    workdir = Path(tempfile.mkdtemp(prefix=f"elt_rl_{task.task_id}_"))
    task.setup(workdir)

    make_toolbox = getattr(task, "make_toolbox", None)
    if callable(make_toolbox):
        toolbox = make_toolbox(workdir=workdir, timeout_sec=timeout_sec)
    else:
        toolbox = WorkspaceToolbox(workdir=workdir, timeout_sec=timeout_sec)

    agent_tools = ELTAgentTools(toolbox)
    tools = [agent_tools.run_bash, agent_tools.read_file, agent_tools.write_file]

    initial_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]

    async def reward_fn(_history: list) -> tuple[float, dict[str, float]]:
        try:
            reward, raw_metrics = await asyncio.to_thread(task.grade, workdir)
            metrics = {
                k: float(v)
                for k, v in raw_metrics.items()
                if isinstance(v, (int, float))
            }
            return float(reward), metrics
        finally:
            await asyncio.to_thread(toolbox.close)
            task_cleanup = getattr(task, "cleanup", None)
            if cleanup_on_grade and callable(task_cleanup):
                await asyncio.to_thread(task_cleanup, workdir)
            if cleanup_on_grade:
                shutil.rmtree(workdir, ignore_errors=True)

    return workdir, tools, initial_messages, reward_fn


def make_message_env(
    task: ELTTask,
    *,
    max_turns: int = 10,
    timeout_sec: int = 30,
    cleanup_on_grade: bool = True,
) -> tuple[AgentToolMessageEnv, Path]:
    """Create one isolated AgentToolMessageEnv (great for unit tests)."""
    workdir, tools, initial_messages, reward_fn = _build_env_parts(
        task, timeout_sec=timeout_sec, cleanup_on_grade=cleanup_on_grade
    )
    env = AgentToolMessageEnv(
        tools=tools,
        initial_messages=initial_messages,
        max_turns=max_turns,
        reward_fn=reward_fn,
    )
    return env, workdir


def make_tinker_env(
    task: ELTTask,
    renderer: Renderer,
    *,
    model_name: str | None = None,
    max_turns: int = 10,
    timeout_sec: int = 30,
    cleanup_on_grade: bool = True,
) -> Env:
    """Create one token-level Env ready for Tinker's RL training loop."""
    _workdir, tools, _default_messages, reward_fn = _build_env_parts(
        task, timeout_sec=timeout_sec, cleanup_on_grade=cleanup_on_grade
    )
    prefix = renderer.create_conversation_prefix_with_tools(
        tools=[t.to_spec() for t in tools],
        system_prompt=SYSTEM_PROMPT,
    )
    initial_messages = [*prefix, {"role": "user", "content": task.prompt}]
    return build_agent_tool_env(
        renderer=renderer,
        tools=tools,
        initial_messages=initial_messages,
        reward_fn=reward_fn,
        model_name=model_name,
        max_turns=max_turns,
    )
