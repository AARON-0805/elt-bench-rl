from dataclasses import dataclass
from typing import Sequence

import chz
from tinker_cookbook.model_info import get_recommended_renderer_name
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer

from elt_bench_rl.env import ELTTask, make_tinker_env
from elt_bench_rl.local_task import LocalDuckDBELTTask


@dataclass
class ELTEnvGroupBuilder(EnvGroupBuilder):
    """Creates a group of parallel environments for one ELT task (GRPO-ready)."""

    task_kind: str
    task_name: str
    model_name: str
    destination: str = "snowflake"
    renderer_name: str | None = None
    group_size: int = 4
    max_turns: int = 10
    timeout_sec: int = 30
    elt_bench_dir: str | None = None

    def _make_task(self) -> ELTTask:
        if self.task_kind == "local":
            return LocalDuckDBELTTask()
        if self.task_kind == "elt_bench":
            from elt_bench_rl.elt_task import OfficialELTBenchTask

            return OfficialELTBenchTask(
                task_name=self.task_name,
                elt_bench_dir=self.elt_bench_dir,
                destination=self.destination,
            )
        raise ValueError(f"Unknown task_kind: {self.task_kind}")

    async def make_envs(self) -> Sequence[Env]:
        tokenizer = get_tokenizer(self.model_name)
        r_name = self.renderer_name or get_recommended_renderer_name(self.model_name)
        renderer = get_renderer(r_name, tokenizer, model_name=self.model_name)

        envs: list[Env] = []
        for _ in range(self.group_size):
            task = self._make_task()
            envs.append(
                make_tinker_env(
                    task=task,
                    renderer=renderer,
                    model_name=self.model_name,
                    max_turns=self.max_turns,
                    timeout_sec=self.timeout_sec,
                )
            )
        return envs


class ELTRLDataset(RLDataset):
    """Batches ELTEnvGroupBuilders for Tinker's RL training loop."""

    def __init__(self, builders: list[ELTEnvGroupBuilder], batch_size: int = 1):
        self.builders = builders
        self.batch_size = max(1, batch_size)

    def get_batch(self, index: int) -> Sequence[ELTEnvGroupBuilder]:
        start = index * self.batch_size
        return self.builders[start : start + self.batch_size]

    def __len__(self) -> int:
        return (len(self.builders) + self.batch_size - 1) // self.batch_size


@chz.chz
class ELTRLDatasetBuilder(RLDatasetBuilder):
    """Top-level config builder passed into tinker_cookbook.rl.train.Config."""

    model_name: str
    task_kind: str = "local"
    tasks: str = "local_customer_spend"
    destination: str = "snowflake"
    renderer_name: str | None = None
    group_size: int = 4
    batch_size: int = 1
    max_turns: int = 10
    timeout_sec: int = 30
    elt_bench_dir: str | None = None

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        task_list = [t.strip() for t in self.tasks.split(",") if t.strip()]
        builders = [
            ELTEnvGroupBuilder(
                task_kind=self.task_kind,
                task_name=task_name,
                model_name=self.model_name,
                destination=self.destination,
                renderer_name=self.renderer_name,
                group_size=self.group_size,
                max_turns=self.max_turns,
                timeout_sec=self.timeout_sec,
                elt_bench_dir=self.elt_bench_dir,
            )
            for task_name in task_list
        ]
        return ELTRLDataset(builders=builders, batch_size=self.batch_size), None
