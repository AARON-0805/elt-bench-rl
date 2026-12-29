import argparse
import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path

from tinker_cookbook.model_info import get_recommended_renderer_name
from tinker_cookbook.rl import train

from elt_bench_rl.dataset import ELTRLDatasetBuilder


def build_config(
    *,
    model_name: str = "Qwen/Qwen3.5-4B",
    task_kind: str = "local",
    tasks: str | None = None,
    destination: str = "snowflake",
    group_size: int = 2,
    batch_size: int = 1,
    max_turns: int = 6,
    max_tokens: int = 2048,
    learning_rate: float = 1e-5,
    lora_rank: int = 32,
    max_steps: int = 1,
    timeout_sec: int = 60,
    renderer_name: str | None = None,
    elt_bench_dir: str | None = None,
    log_path: str | None = None,
) -> train.Config:
    resolved_tasks = tasks or (
        "local_customer_spend" if task_kind == "local" else "books"
    )
    resolved_renderer = renderer_name or get_recommended_renderer_name(model_name)
    resolved_log_path = log_path or str(
        Path("runs") / f"{task_kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    dataset_builder = ELTRLDatasetBuilder(
        model_name=model_name,
        task_kind=task_kind,
        tasks=resolved_tasks,
        destination=destination,
        renderer_name=resolved_renderer,
        group_size=group_size,
        batch_size=batch_size,
        max_turns=max_turns,
        timeout_sec=timeout_sec,
        elt_bench_dir=elt_bench_dir,
    )

    return train.Config(
        learning_rate=learning_rate,
        dataset_builder=dataset_builder,
        model_name=model_name,
        renderer_name=resolved_renderer,
        recipe_name="elt_bench_rl",
        max_tokens=max_tokens,
        log_path=resolved_log_path,
        evaluator_builders=[],
        eval_every=20,
        save_every=20,
        lora_rank=lora_rank,
        max_steps=max_steps,
        num_epochs=1,
        remove_constant_reward_groups=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Tinker RL training on local DuckDB or official ELT-Bench tasks."
    )
    parser.add_argument(
        "--task-kind",
        choices=("local", "elt_bench"),
        default="local",
        help="Use 'local' for the fast DuckDB task or 'elt_bench' for warehouse tasks.",
    )
    parser.add_argument(
        "--destination",
        default="snowflake",
        help="Registered warehouse destination adapter (default: snowflake).",
    )
    parser.add_argument(
        "--tasks",
        default=None,
        help="Comma-separated task names (defaults to 'local_customer_spend' or 'books').",
    )
    parser.add_argument(
        "--model-name",
        default="Qwen/Qwen3.5-4B",
        help="Base model supported by Tinker.",
    )
    parser.add_argument("--renderer-name", default=None)
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--timeout-sec", type=int, default=60)
    parser.add_argument("--elt-bench-dir", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and print the Tinker train.Config without calling the API.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_config(
        model_name=args.model_name,
        task_kind=args.task_kind,
        tasks=args.tasks,
        destination=args.destination,
        group_size=args.group_size,
        batch_size=args.batch_size,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        max_steps=args.max_steps,
        timeout_sec=args.timeout_sec,
        renderer_name=args.renderer_name,
        elt_bench_dir=args.elt_bench_dir,
        log_path=args.log_path,
    )

    print("Resolved Tinker RL config:")
    print(f"  model_name:    {config.model_name}")
    print(f"  renderer_name: {config.renderer_name}")
    print(f"  task_kind:     {config.dataset_builder.task_kind}")
    print(f"  destination:   {config.dataset_builder.destination}")
    print(f"  tasks:         {config.dataset_builder.tasks}")
    print(f"  group_size:    {config.dataset_builder.group_size}")
    print(f"  max_turns:     {config.dataset_builder.max_turns}")
    print(f"  max_steps:     {config.max_steps}")
    print(f"  log_path:      {config.log_path}")

    if args.dry_run:
        print("Dry run complete (no Tinker API calls made).")
        return

    if not os.environ.get("TINKER_API_KEY"):
        print(
            "Error: TINKER_API_KEY is not set. Run:\n"
            "  export TINKER_API_KEY='your-key-here'\n"
            "and re-run this command.",
            file=sys.stderr,
        )
        sys.exit(1)

    asyncio.run(train.main(config))


if __name__ == "__main__":
    main()
