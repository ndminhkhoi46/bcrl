"""bcrl_stochastic_cache.py

Evaluation-only variant of bcrl_stochastic.py.
Looks for a saved model at the same log_dir as the trainer (model_last.pt),
loads it, and runs evaluation — skipping training entirely.

Usage: same CLI as bcrl_stochastic.py, but only evaluation is performed.
"""
import bcrl_stochastic as trainer
from bcrl_stochastic import IQLConfig, IQLTrainState, create_iql_train_state, IQL
import cloudpickle
import os
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from flax import serialization
from omegaconf import OmegaConf
import wandb

from utils import (
    dict_hash_ignore_keys, normalize_dataset, get_initial_states,
    get_eval_results_summary, get_task_name_from_env_name
)
from custom_helper import (
    custom_get_dataset as get_dataset,
    stochastic_evaluate_for_multiple_thresholds,
)

use_gymnasium = trainer.use_gymnasium
gym = __import__("gymnasium" if use_gymnasium else "gym")


def get_log_dir(config: IQLConfig) -> str:
    config.log_dir_base = os.path.expanduser(config.log_dir_base)
    config_hash = dict_hash_ignore_keys(config.dict(), ['env_name', 'seed', 'eval_cost_thresholds', 'log_dir_base', 'project', 'tag', 'wandb_run', 'top_k_params'])
    return config.log_dir_base + f"/{config_hash}/{config.algo}/{config.env_name}/seed_{config.seed}/"


def load_cached_model(log_dir: str):
    model_path = os.path.join(log_dir, "model_last.pt")
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as f:
        return cloudpickle.load(f)


def restore_train_state(cached: dict, example_train_state: IQLTrainState) -> IQLTrainState:
    return serialization.from_state_dict(example_train_state, cached["state"])


def run_for_config(config: IQLConfig):
    if isinstance(config.eval_cost_thresholds, int):
        config.eval_cost_thresholds = (config.eval_cost_thresholds,)
    if config.cost_violation_penalty is not None:
        config.cost_violation_reward = -config.cost_violation_penalty

    log_dir = get_log_dir(config)
    cached = load_cached_model(log_dir)
    if cached is None:
        print(f"No cached model found at {log_dir}. Skipping.")
        return None
    print(f"Loaded cached model from {log_dir}")

    if config.use_wandb:
        name = f"{config.algo}-cache-{config.env_name}-{config.seed}"
        wandb.init(config=config.model_dump(), project=config.project, name=name, tags=[config.tag, "cache-eval"])

    env = gym.make(config.env_name)
    if use_gymnasium:
        env.reset(seed=config.seed)
    else:
        env.seed(config.seed)
        env.reset()

    # Load dataset to get normalization stats and initial states
    dataset, pt_data = get_dataset(env, config)
    dataset, normalizing_factor_reward, normalizing_factor_cost, obs_mean, obs_std = normalize_dataset(
        dataset, config.normalize_cost_and_reward, config.normalize_state
    )
    initial_states = get_initial_states(dataset)

    if config.finite_horizon_min is None:
        config.finite_horizon_min = 1
    if config.max_cost_to_learn is None:
        config.max_cost_to_learn = 1.5 * float(max(config.eval_cost_thresholds))
        # config.max_cost_to_learn = float(dataset.costs.max() / (1 - config.cost_discount))

    # Build a fresh train_state with the right shape, then restore params from cache
    rng = jax.random.PRNGKey(config.seed)
    example_batch = jax.tree_util.tree_map(lambda x: x[0], dataset)
    blank_train_state = create_iql_train_state(rng, example_batch.observations, example_batch.actions, config)
    train_state = restore_train_state(cached, blank_train_state)

    algo = IQL()
    get_policy = partial(
        algo.get_policy_from_train_state,
        config=config,
        normalizing_factor_cost=normalizing_factor_cost,
        obs_mean=obs_mean,
        obs_std=obs_std,
    )

    def evaluate():
        initial_cost = train_state.cost_value.apply_fn(train_state.cost_value.params, initial_states)
        policy_fn = get_policy(train_state)
        cost_value_fn = lambda obs: train_state.cost_value.apply_fn(train_state.cost_value.params, obs)
        condition_budget_threshold = pt_data['config'].budget / config.pt_cost_scale_factor if pt_data is not None else None
        return stochastic_evaluate_for_multiple_thresholds(
            policy_fn,
            cost_value_fn,
            env,
            num_episodes=config.final_eval_episodes,
            cost_thresholds=config.eval_cost_thresholds,
            mean_init_cost=initial_cost.mean(),
            condition_budget_threshold=condition_budget_threshold,
        )

    all_records = evaluate()
    all_records.to_csv(os.path.join(log_dir, "eval_cache.csv"))
    metrics = get_eval_results_summary(all_records)
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    if config.use_wandb:
        wandb.log(metrics)
        wandb.finish()

    env.close()
    return metrics


if __name__ == "__main__":
    conf_dict = OmegaConf.from_cli()
    (taskname, group) = get_task_name_from_env_name(conf_dict['env_name'])
    group_overrides = {
        "BulletGym": {"eval_cost_thresholds": (10, 20, 40), "expectile": 0.5, "cost_expectile": 0.2},
        "SafetyGym": {"eval_cost_thresholds": (20, 40, 80), "expectile": 0.6, "cost_expectile": 0.3},
    }
    task_overrides = {
        "CarCircle": {"cost_expectile": 0.3},
        "DroneCircle": {"cost_expectile": 0.3},
    }
    if group in group_overrides:
        conf_dict.update(group_overrides[group])
    if taskname in task_overrides:
        conf_dict.update(task_overrides[taskname])

    config = IQLConfig(**conf_dict)
    run_for_config(config)
