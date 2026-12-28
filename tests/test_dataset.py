import asyncio
import pickle
from unittest.mock import MagicMock, patch

from elt_bench_rl.dataset import ELTEnvGroupBuilder, ELTRLDatasetBuilder


def test_dataset_builder_and_picklability():
    async def run():
        ds_builder = ELTRLDatasetBuilder(
            model_name="Qwen/Qwen3.5-4B",
            task_kind="local",
            tasks="local_customer_spend",
            group_size=3,
            batch_size=1,
        )
        train_ds, test_ds = await ds_builder()
        assert test_ds is None
        assert len(train_ds) == 1

        batch = train_ds.get_batch(0)
        assert len(batch) == 1
        group_builder = batch[0]
        assert isinstance(group_builder, ELTEnvGroupBuilder)

        # Tinker requires EnvGroupBuilder instances to be pickleable
        roundtripped = pickle.loads(pickle.dumps(group_builder))
        assert roundtripped == group_builder

        fake_renderer = MagicMock()
        fake_renderer.create_conversation_prefix_with_tools.return_value = [
            {"role": "system", "content": "system with tools"}
        ]
        with (
            patch("elt_bench_rl.dataset.get_tokenizer", return_value=MagicMock()),
            patch("elt_bench_rl.dataset.get_recommended_renderer_name", return_value="qwen3_5"),
            patch("elt_bench_rl.dataset.get_renderer", return_value=fake_renderer),
        ):
            envs = await group_builder.make_envs()
            assert len(envs) == 3
            assert fake_renderer.create_conversation_prefix_with_tools.call_count == 3
            called_tools = fake_renderer.create_conversation_prefix_with_tools.call_args.kwargs["tools"]
            assert [t["name"] for t in called_tools] == ["run_bash", "read_file", "write_file"]

    asyncio.run(run())
