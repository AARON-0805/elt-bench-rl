from elt_bench_rl.train import build_config


def test_build_config_local_and_elt_bench():
    local_cfg = build_config(task_kind="local", max_steps=1, group_size=2)
    assert local_cfg.max_steps == 1
    assert local_cfg.dataset_builder.task_kind == "local"
    assert local_cfg.dataset_builder.tasks == "local_customer_spend"
    assert local_cfg.dataset_builder.group_size == 2
    assert local_cfg.remove_constant_reward_groups is False

    official_cfg = build_config(
        task_kind="elt_bench", tasks="books", max_steps=1, group_size=2
    )
    assert official_cfg.dataset_builder.task_kind == "elt_bench"
    assert official_cfg.dataset_builder.tasks == "books"
