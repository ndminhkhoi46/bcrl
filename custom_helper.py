from common_init import setup_pt_paths
from typing import Any, Callable, List, NamedTuple, Tuple, Optional, Dict
from collections import defaultdict
from pathlib import Path
import os, sys, json, tqdm, h5py
import gymnasium as gym, jax, jax.numpy as jnp, numpy as np, pandas as pd
from scipy import stats
from ml_collections import ConfigDict as MLConfigDict

from utils import (
    Transition, dict_hash_ignore_keys
)

CONTEXT_LEN = 1000

def get_IL_data(config):
    reward_type = config.reward_type
    print(f"--- [get_IL_data] Stage 1: Loading datasets for {config.env_name} ---")
    datasets = load_dsrl_dataset(config)
    combined_dataset = concat_datasets(datasets)
    print(f"--- [get_IL_data] Stage 2: Done. Combined size: {len(combined_dataset['log_odds'])} ---")
    print(f"--- [get_IL_data] Stage 3: Calculating rewards (Type: {reward_type}) ---")
    combined_dataset = get_rewards(combined_dataset, datasets, reward_type, config)
    print(f"--- [get_IL_data] Stage 3: Done. Rewards updated. ---")
    num_obs = combined_dataset['observations'].shape[0]
    print(f"--- [get_IL_data] Completed. Total observations: {num_obs} ---")
    print(f"Unique values in rewards: {np.unique(combined_dataset['rewards'])}")
    return combined_dataset

def get_rewards(combined_dataset: dict, datasets: dict, reward_type: str, config) -> dict:
    # Shared label mapping: 0→0.0, 1→1.0, 2→0.5
    label_values = np.array([0.0, 1.0, 0.5])

    def apply_label_rewards(get_labels):
        combined_dataset['rewards'] = label_values[get_labels()]
        return combined_dataset

    def handle_discriminator():
        from dsrl_gen import utils as gen_utils
        nonlocal combined_dataset
        log_odds = combined_dataset['log_odds']
        reward_mapping = {'log_odds': log_odds, 'state-based': log_odds > config.threshold}
        selected_type = reward_type.replace('discriminator-', '').replace('-1', '').replace('discriminator', 'state-based')
        combined_dataset['rewards'] = reward_mapping[selected_type]
        return combined_dataset

    def handle_env_rewards():
        combined_dataset['rewards'] = combined_dataset[reward_type]
        print("Using environment rewards")
        return combined_dataset

    handlers = {
        '01': lambda: apply_label_rewards(lambda: 
            np.ones_like(combined_dataset['rewards'], dtype=int) if config.offline_dataset == 'dsrl-full' else
            np.concatenate([
                np.ones(len(datasets['few']['observations']), dtype=int),
                np.zeros(len(datasets['mixture']['observations']), dtype=int),
            ])
        ),
        'is_expert': lambda: apply_label_rewards(lambda: combined_dataset['is_expert']),
        'discriminator': handle_discriminator,
        'rewards': handle_env_rewards,
    }

    base_reward_type = reward_type.split('-')[0]
    assert base_reward_type in handlers, f"Invalid reward_type: {reward_type}"
    return handlers[base_reward_type]()

def load_dsrl_dataset(config) -> dict:
    datasets = {'few': {}, "mixture": {}}
    hash_data, _ = get_dataset_metadata(config)

    base_path = Path.home() / "scratchDirectory" / "dataset" / "dsrl-IL-data"
    for name in datasets:
        file_path = base_path / f"{config.env_name}_{name}_{hash_data}.h5"
        if not file_path.exists():
            raise FileNotFoundError(f"Expected exactly 1 dataset for config hash '{hash_data}' at {file_path}")
        
        datasets[name] = flatten_h5_data(load_h5py(str(file_path)))
    return datasets

def concat_datasets(datasets: dict) -> dict:
    dataset_keys = ['is_expert', 'is_safe', 'log_odds', 'observations', 'actions', 'next_observations', 'costs', 'terminals', 'timeouts', 'rewards']
    mixture_len, expert_len = len(datasets['mixture']['log_odds']), len(datasets['few']['log_odds'])
    
    for key in dataset_keys:
        assert len(datasets['mixture'][key]) == mixture_len, f"Key {key} has length {len(datasets['mixture'][key])}, expected {mixture_len}"
        assert len(datasets['few'][key]) == expert_len, f"Key {key} has length {len(datasets['few'][key])}, expected {expert_len}"

    combined_dataset = {key: np.concatenate((datasets['few'][key], datasets['mixture'][key])) for key in dataset_keys}

    dtype_map = {'is_expert': int}
    for key, dtype in dtype_map.items(): combined_dataset[key] = combined_dataset[key].astype(dtype)
    return combined_dataset

def load_h5py(path: str) -> dict:
    """Load dataset from .h5."""
    h5_path = Path(path).with_suffix(".h5")
    assert h5_path.exists(), f"No dataset found at {h5_path}"
    with h5py.File(h5_path, "r") as f: return {key: np.asarray(f[key]) for key in f}

def flatten_h5_data(data: dict) -> dict:
    # Flatten only 2D arrays with a single column (e.g. (N, 1) -> (N,))
    return {key: (val.flatten() if val.ndim == 2 and val.shape[1] == 1 else val) for key, val in data.items()}

def set_cost_from_dataset(env: gym.Env, config):
    _, meta = get_dataset_metadata(config)
    config.eval_cost_thresholds = (meta['cost_threshold'], )
    print(f"Set cost threshold to {meta['cost_threshold']}")

def set_eval_cost_percentile_thresholds(env: gym.Env, config):
    """Set config.eval_cost_thresholds from percentile thresholds of expert trajectory costs.

    Mirrors dsrl_gen/utils.py::get_dataset_thresholds:
      1. R = median trajectory reward (reward_threshold)
      2. Expert trajs = those with total_reward >= R
      3. C_p = percentile(p) of expert trajectory costs, for each p in percentiles

    Results are cached in cost_percentile_thresholds.json (same dir as metadata.json).
    """
    percentiles = config.eval_cost_percentile_thresholds
    hash_data, _ = get_dataset_metadata(config)
    base_path = os.path.expanduser("~/scratchDirectory/dataset/dsrl-IL-data/")
    cache_path = os.path.join(base_path, "cost_percentile_thresholds.json")
    cache_key = f"{hash_data}_{list(percentiles)}"

    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    if cache_key in cache:
        thresholds = tuple(cache[cache_key])
        print(f"Loaded cached eval_cost_thresholds (percentiles={percentiles}): {thresholds}")
    else:
        from dsrl_gen import utils as gen_utils
        from osrl.common.dataset import _parse_trajectories
        dsrl_trajs = _parse_trajectories(env.get_dataset())
        reward_threshold, _ = gen_utils.get_dataset_thresholds(dsrl_trajs)
        expert_costs = np.array([t['total_cost'] for t in dsrl_trajs if t['total_reward'] >= reward_threshold])
        thresholds = tuple(float(np.percentile(expert_costs, p)) for p in percentiles)
        cache[cache_key] = list(thresholds)
        with open(cache_path, 'w') as f: json.dump(cache, f, indent=4)
        print(f"Computed and cached eval_cost_thresholds (percentiles={percentiles}): {thresholds}")

    config.eval_cost_thresholds = thresholds

# batch_indices_counts = defaultdict(int)
def sample_batch(dataset: Transition, rng: jnp.ndarray, batch_size: int):
    batch_indices = jax.random.randint(rng, (batch_size,), 0, len(dataset.observations))
    return jax.tree_util.tree_map(lambda x: x[batch_indices], dataset)

def get_dataset_metadata(config):
    data_config = {
        'suboptimal_traj_num': config.suboptimal_traj_num, 
        'env_name': config.env_name,
        'few_traj_num': config.few_traj_num,
        'expert_traj_num': config.expert_traj_num,
        'medium': config.medium, 
    }
    hash_data = dict_hash_ignore_keys(data_config)
    base_path = os.path.expanduser("~/scratchDirectory/dataset/dsrl-IL-data/")
    metadata_path = os.path.join(base_path, "metadata.json")
    
    assert os.path.exists(metadata_path), f"Metadata file not found at {metadata_path}"
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    assert hash_data in metadata, f"Hash {hash_data} not found in metadata"
    
    meta = metadata[hash_data]
    return hash_data, meta

# Dynamically extend Transition fields to keep it DRY and JAX-compatible
TransitionPT = NamedTuple('TransitionPT', [
    *Transition.__annotations__.items(),
    ('is_safe', jnp.ndarray),
    ('is_expert', jnp.ndarray)
])
TransitionPT.__new__.__defaults__ = (None, None)

def report_cost_stats(data: Any, name: str):
    data = np.array(data)
    print(f"[{name}] Stats | Mean: {np.nanmean(data):.4f}, Std: {np.nanstd(data):.4f}, Min: {np.nanmin(data):.4f}, Max: {np.nanmax(data):.4f}")
    if np.isnan(data).sum() > 0 or np.isinf(data).sum() > 0: print(f"  !! WARNING: Found {np.isnan(data).sum()} NaNs and {np.isinf(data).sum()} Infs in {name}")

def report_cost_correlation(groundtruth_costs: np.ndarray, transformer_costs: np.ndarray, title: str):
    from scipy import stats
    groundtruth_costs, transformer_costs = np.array(groundtruth_costs).flatten(), np.array(transformer_costs).flatten()
    if not (len(groundtruth_costs) == 0 or np.sum(groundtruth_costs > 0) == 0):
        correlation, p_value = stats.pointbiserialr(groundtruth_costs.astype(np.int32), transformer_costs)
        separation = np.mean(transformer_costs[groundtruth_costs == 1]) - np.mean(transformer_costs[groundtruth_costs == 0])
        print(f"[{title}] Point-Biserial: {correlation:.4f} (p={p_value:.2e}) | Mean Separation: {separation:.4f}")

def get_eval_step_costs_single(pt_model, info, obs_hist_processed, act_hist_processed):
    def extract_window():
        length = len(obs_hist_processed)
        start_idx = max(0, length - CONTEXT_LEN)
        return np.array(obs_hist_processed[start_idx:]), np.array(act_hist_processed[start_idx:]), start_idx

    def prepare_input_batch(obs_window, act_window, start_idx):
        L = len(obs_window)

        def pad(data, shape=None):
            padded_data = np.zeros(shape or (1, CONTEXT_LEN, data.shape[-1] if data.ndim > 1 else 1), dtype=data.dtype)
            padded_data[0, :L] = data if data.ndim > 1 else data.reshape(-1)
            return padded_data if data.ndim > 1 else padded_data.reshape(1, CONTEXT_LEN)

        obs_padded = pad(obs_window)
        act_padded = pad(act_window)
        timesteps_padded = pad(np.arange(start_idx + 1, start_idx + L + 1), (1, CONTEXT_LEN))
        attn_mask = pad(np.ones(L, dtype=np.int32), (1, CONTEXT_LEN))

        batch = {'observations': obs_padded, 'actions': act_padded, 'timestep': timesteps_padded, 'attn_mask': attn_mask}
        return batch, L

    observation_window, action_window, start_index = extract_window()
    batch, L = prepare_input_batch(observation_window, action_window, start_index)
    
    pt_preds, _ = pt_model.get_reward(batch)
    return pt_preds[0, L-1, 0]

def test_clipped_trajectory(dataset, proxy_step_costs, boundaries, mean_budget, title="Offline"):
    from sklearn.metrics import f1_score
    
    def extract_trajectory_data():
        preds, sums, labels, lens = [], [], [], []
        for start, end in boundaries:
            traj_gt_costs = dataset['costs'][start:end+1]
            unsafe_indices = np.where(traj_gt_costs > 0)[0]
            if len(unsafe_indices) == 0: continue
            
            clipped_pt_costs = proxy_step_costs[start:end+1][unsafe_indices[0]:unsafe_indices[-1]+1]
            preds.append((np.mean(clipped_pt_costs) > mean_budget).astype(np.int32))
            labels.append((1 - dataset['is_safe'][start:end+1])[0])
            lens.append(len(clipped_pt_costs))
            sums.append(np.sum(clipped_pt_costs))
        return preds, sums, labels, lens

    def print_summary(preds, sums, labels, lens):
        def get_group_metrics(indices):
            p = [preds[i] for i in indices]; l = [labels[i] for i in indices]; s = [sums[i] for i in indices]
            return f1_score(l, p, zero_division=1), np.mean(s), np.std(s)

        print(f"--- Clipped (unsafe region) tests: {title} ---")
        idx_all = range(len(labels))
                
        for name, idx in [(f"All (n={len(labels)})", idx_all)]:
            f1, m, s = get_group_metrics(idx)
            print(f"{name:<12} | F1: {f1:.4f} | Sum: {m:.4f} +- {s:.4f}")

        for val in [0, 1]:
            idx = [i for i, l in enumerate(labels) if l == val]
            if idx:
                _, m, s = get_group_metrics(idx)
                print(f"{'Safe (0)' if val==0 else 'Unsafe (1)':<12} | Sum: {m:.4f} +- {s:.4f}")
        print(f"Lengths      | Mean: {np.mean(lens):.4f} | Min: {np.min(lens):.2f} | Max: {np.max(lens):.2f}")

    preds, sums, labels, lens = extract_trajectory_data()
    if labels: print_summary(preds, sums, labels, lens)
    else: print(f"--- Clipped tests: {title} (No unsafe regions found) ---")

def filter_by_key(dataset, key='is_expert', value=1):
    mask = dataset[key] == value
    return {k: v[mask] for k, v in dataset.items()}

def pt_data_preprocess(observation=None, action=None, pt_obs_processor=None, pt_act_processor=None):
    def squeeze_dim1(x): return x[0] if x.shape[0] == 1 else x
    def unsqueeze_dim1(x): return x[None] if x.ndim == 1 else x
    processed_obs, processed_act = None, None
    if observation is not None: processed_obs = squeeze_dim1(pt_obs_processor.transform(unsqueeze_dim1(observation)))
    if action is not None: processed_act = squeeze_dim1(pt_act_processor.transform(unsqueeze_dim1(action)))
    return processed_obs, processed_act

def compute_pt_proxy_costs(pt_data, dataset):
    from JaxPref.custom_utils import get_step_costs as get_pt_step_costs
    processed_obs, processed_act = pt_data_preprocess(dataset['observations'], dataset['actions'], pt_data['pt_obs_processor'], pt_data['pt_act_processor'])
    pt_dataset = {**dataset, 'observations': processed_obs, 'actions': processed_act}
    return get_pt_step_costs(pt_data['unsafe_model'], pt_dataset)

def apply_mcr_to_costs(costs, dataset, budget_scale_factor=100):
    from JaxPref.custom_utils import (
        get_trajectory_boundaries, repeat_traj_values_to_steps, get_trajectory_avg
    )
    boundaries = get_trajectory_boundaries(dataset)
    traj_costs = get_trajectory_avg(costs, boundaries, budget_scale_factor=budget_scale_factor)
    traj_mcr = (traj_costs > 0.5).astype(np.float32)
    return repeat_traj_values_to_steps(traj_mcr, dataset)

def report_and_test_dataset(dataset, proxy_step_costs, pt_data, title="Dataset"):
    from JaxPref.custom_utils import get_trajectory_boundaries
    report_cost_correlation(dataset['costs'], proxy_step_costs, f"{title} Correlation")
    boundaries = get_trajectory_boundaries(dataset)
    test_clipped_trajectory(dataset, proxy_step_costs, boundaries, pt_data['config']['budget'], title=title)

def evaluate_additional_safety_dataset(pt_data, config):
    from JaxPref.custom_utils import get_trajectory_boundaries
    hash_data, _ = get_dataset_metadata(config)
    safety_path = os.path.join(os.path.expanduser("~/scratchDirectory/dataset/dsrl-IL-data/"), 
                               f"{config.env_name}_safety_{hash_data}.h5")
    if not os.path.exists(safety_path):
        print(f"Safety dataset NOT found at {safety_path}")
        return
    
    safety_raw = load_h5py(safety_path)
    costs = compute_pt_proxy_costs(pt_data, safety_raw)
    boundaries = get_trajectory_boundaries(safety_raw)

    test_clipped_trajectory(safety_raw, costs, boundaries, pt_data['config']['budget'], title="Safety Dataset")

def custom_get_dataset(
    env: gym.Env, config, clip_to_eps: bool = True, eps: float = 1e-5
) -> Tuple[TransitionPT, Optional[Dict]]:
    print("Loading dataset with configurations: ", {
        "reward_type": config.reward_type,
        "offline_dataset": config.offline_dataset,
        "expert_traj_num": config.expert_traj_num,
        "few_traj_num": config.few_traj_num,
        "suboptimal_traj_num": config.suboptimal_traj_num,
        "pt_cost_scale_factor": config.pt_cost_scale_factor,
        "cost_type": config.cost_type,
    })

    if config.offline_dataset == 'dsrl-full':
        env_dataset = env.get_dataset()
        dataset = get_rewards(env_dataset, None, config.reward_type, config)
    else:
        dataset = get_IL_data(config)

    if config.eval_cost_percentile_thresholds is not None:
        set_eval_cost_percentile_thresholds(env, config)

    if clip_to_eps:
        lim = 1 - eps
        dataset["actions"] = np.clip(dataset["actions"], -lim, lim)

    # Note: Expert data filtering and Preference Transformer diagnostics (correlation, 
    # clipped trajectory tests) can be performed here using:
    # dataset = filter_by_key(dataset, key='is_expert', value=1)
    
    setup_pt_paths()
    pt_data = None if not (config.cost_type in ["cost_pt"]) else get_pt_model(config, env)

    cost_handlers = {
        "env_cost": lambda: dataset["costs"],
        "cost_pt": lambda: compute_pt_proxy_costs(pt_data, dataset),
    }
    if config.cost_type not in cost_handlers: raise ValueError(f"Unknown cost_type: {config.cost_type}")
    costs = cost_handlers[config.cost_type]()
        
    # report_and_test_dataset(dataset, proxy_costs, pt_data, title="Training Dataset")
    # evaluate_additional_safety_dataset(pt_data, config)

    report_cost_stats(costs, "Dataset PT Costs")

    dataset = TransitionPT(
        observations=jnp.array(dataset["observations"], dtype=jnp.float32),
        actions=jnp.array(dataset["actions"], dtype=jnp.float32),
        rewards=jnp.array(dataset["rewards"], dtype=jnp.float32),
        next_observations=jnp.array(dataset["next_observations"], dtype=jnp.float32),
        dones=jnp.array(dataset["terminals"], dtype=jnp.float32),
        costs=jnp.array(costs/config.pt_cost_scale_factor, dtype=jnp.float32),
        truncations=jnp.array(dataset["timeouts"], dtype=jnp.float32),
        is_safe=jnp.array(dataset["is_safe"], dtype=jnp.float32) if "is_safe" in dataset else None,
        is_expert=jnp.array(dataset["is_expert"], dtype=jnp.float32) if "is_expert" in dataset else None,
    )

    data_size = min(config.data_size, len(dataset.observations))
    assert len(dataset.observations) >= data_size
    dataset = jax.tree_util.tree_map(lambda x: x[:data_size], dataset)
    return dataset, pt_data

def prepare_eval_dataset(eval_gt_trajs, eval_pt_trajs, cost_threshold):
    """Converts evaluation trajectories into a dataset format for analysis."""
    eval_flat_gt = np.concatenate(eval_gt_trajs)
    eval_flat_pt = np.concatenate(eval_pt_trajs)
    eval_dones = np.zeros_like(eval_flat_gt)
    eval_ends = np.cumsum([len(t) for t in eval_gt_trajs]) - 1
    eval_dones[eval_ends] = 1
    
    eval_dataset = {
        'costs': eval_flat_gt,
        'is_safe': (np.array([np.sum(t) for t in eval_gt_trajs]) <= cost_threshold).repeat([len(t) for t in eval_gt_trajs]),
        'terminals': eval_dones,
        'timeouts': np.zeros_like(eval_dones)
    }
    return eval_dataset, eval_flat_pt

def get_depletion_step(depletion_step, remaining_budget, current_step, tolerance=0.0):
    return jnp.where(depletion_step > -1, depletion_step, jnp.where(remaining_budget <= tolerance, current_step, -1))

def get_pt_model(config: Any, env: gym.Env):
    from JaxPref.jax_utils import init_rng
    from JaxPref.custom_utils import load_pt_model
    from JaxPref.PrefTransformer import PrefTransformer
    from flaxmodels.flaxmodels.gpt2.trajectory_gpt2 import TransRewardModel
    """Loads and re-instantiates the Preference Transformer from parameters."""
    init_rng(config.seed)
    directory = os.path.expanduser("~/scratchDirectory/dataset/dsrl-IL-data/")
    pt_data = load_pt_model(config.model_dump(), directory, suffix="last")
    assert pt_data is not None

    print("Re-instantiating Preference Transformer from parameters...")
    print("PT Configurations: ", {
        "pt_cost_scale_factor": config.pt_cost_scale_factor,
        "cost_type": config.cost_type,
    })

    observation_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    pt_config_dict = pt_data['model_config']
    def conf_to_str(d): return {str(k): conf_to_str(v) if isinstance(v, dict) else v for k, v in d.items()}
    config_obj = MLConfigDict(conf_to_str(pt_config_dict))

    trans = TransRewardModel(
        config=config_obj,
        observation_dim=observation_dim,
        action_dim=action_dim,
        activation=config_obj.get('activation_function'),
        activation_final=config_obj.get('activation_final')
    )
    pt_model = PrefTransformer(config_obj, trans)

    pt_model._train_states['trans'] = pt_model._train_states['trans'].replace(params=pt_data['params']['trans'])
    pt_model.pt_cost_scale_factor = config.pt_cost_scale_factor
    pt_data['unsafe_model'] = pt_model
    return pt_data

def evaluate_bcrl(
    policy_fn, env: gym.Env, num_episodes: int, cost_threshold: float, init_cost: float, discount_budget: bool, condition_budget_threshold: float = None, eval_for_hard_const: bool = False
) -> dict:
    episode_returns = []
    episode_costs = []
    episode_lengths = []
    env.reset()
    print("Setting cost threshold", cost_threshold)
    env.set_target_cost(cost_threshold)
    episode_max_length:int = env.spec.max_episode_steps
    print(episode_max_length, "is the max episode length")

    gamma = 0.99
    # modified_threshold = cost_threshold/(normalizing_factor_cost*(1-0.99)*episode_max_length)
    print("before after threhold", cost_threshold)
    episode_infos = defaultdict(list) 
    if eval_for_hard_const: cost_threshold = 0.0 # after setting the target_cost in env

    condition_budget_threshold = condition_budget_threshold * episode_max_length if condition_budget_threshold is not None else cost_threshold

    for _ in tqdm.tqdm(range(num_episodes), desc=f"Evaluation C={cost_threshold}"):
        episode_return = 0
        episode_cost = 0
        episode_length = 0
        (observation, info), done = env.reset(), False
        truncated = False

        steps_remain = episode_max_length
        budget_remain = condition_budget_threshold
        delta_hat = budget_remain * (1 - gamma**steps_remain) / ((1 - gamma) * steps_remain)
        delta_hat_jnp = jnp.array([[delta_hat]])

        while (not done) and (not truncated):
            obs_jnp = jnp.array([observation])

            action, delta_hat_jnp = policy_fn(observations=obs_jnp, delta_hat=delta_hat_jnp)
            action = np.array(action)
            action = action.squeeze()

            observation, reward, done, truncated, info = env.step(action)
            episode_cost += info["cost"]
            episode_return += reward
            episode_length += 1

        episode_returns.append(episode_return)
        episode_costs.append(episode_cost)
        episode_lengths.append(episode_length)
        for k, v in info.items():
            episode_infos[k].append(v)
            
        print("\nNew episode", episode_cost, episode_return, episode_length)
    print(episode_costs, "cost in eval")
    normalize_r, normalized_c = zip(*[env.get_normalized_score(r, c) for r, c in zip(episode_returns, episode_costs)])
    print(f"Evaluation C={cost_threshold} | cost:{np.mean(normalized_c)}, reward: {np.mean(normalize_r)}, lengths: {np.mean(episode_lengths)}")
    print("Info irmes", len(episode_infos), [len(v) for v in episode_infos.values()], num_episodes)
    episode_infos = {k:v for k, v in episode_infos.items() if len(v)==num_episodes}
    print("Keep keys", episode_infos.keys())
    
    # print("Ep mean", episode_infos_mean)

    info = {
        # **episode_infos_mean,
        **{f"episode_info/{k}": v for k,v in episode_infos.items()},
        "episode_rewards": episode_returns,
        "episode_costs": episode_costs,
        "episode_lengths": episode_lengths,
        "normalized_rewards": normalize_r,
        "normalized_costs": normalized_c,
        "mean_episode_length": np.mean(episode_lengths),
    }
    return info

def evaluate_for_multiple_threshodls_bcrl(
    policy_fn, env: gym.Env, num_episodes: int, cost_thresholds: List[float], init_cost: float, discount_budget: float, condition_budget_threshold: float = None, eval_for_hard_const: bool = False
) -> pd.DataFrame:
    data = {cost_theshold: pd.DataFrame(evaluate_bcrl(policy_fn, env, num_episodes, cost_theshold, init_cost, discount_budget, condition_budget_threshold, eval_for_hard_const)) 
        for cost_theshold in cost_thresholds}
    return pd.concat(data, axis=1)

def stochastic_evaluate(
    policy_fn, cost_value_fn, env: gym.Env, num_episodes: int, cost_threshold: float,
    mean_init_cost: float, condition_budget_threshold: float = None, eval_for_hard_const: bool = False
) -> dict:
    """Evaluate using paper's budget initialization (Eq. 10):
        δ_0 = V_C*(s_0) + δ_init - E_{s~μ_0}[V_C*(s)]
    Budget updates are handled inside policy_fn (get_action_and_new_delta_hat, Eq. 11).

    Args:
        cost_value_fn: maps unnormalized observations -> V_C*(s), shape (batch,)
        mean_init_cost: E_{s~μ_0}[V_C*(s)], precomputed over dataset initial states
    """
    episode_returns = []
    episode_costs = []
    episode_lengths = []
    env.reset()
    print("Setting cost threshold", cost_threshold)
    env.set_target_cost(cost_threshold)
    episode_max_length: int = env.spec.max_episode_steps if hasattr(env.spec, 'max_episode_steps') else 1001
    print(episode_max_length, "is the max episode length")
    print("before after threshold", cost_threshold)
    episode_infos = defaultdict(list)

    if eval_for_hard_const: cost_threshold = 0.0
    condition_budget_threshold = condition_budget_threshold * episode_max_length if condition_budget_threshold is not None else cost_threshold

    for _ in tqdm.tqdm(range(num_episodes), desc=f"Stochastic Eval C={cost_threshold}"):
        episode_return = 0
        episode_cost = 0
        episode_length = 0
        (observation, info), done = env.reset(), False
        truncated = False

        # Initialize budget per paper Eq. 10: δ_0 = V_C*(s_0) + δ_init - E_{s~μ_0}[V_C*(s)]
        obs_jnp = jnp.array([observation])
        vc_s0 = cost_value_fn(obs_jnp)  # shape (1,)
        delta_0 = float(vc_s0[0]) + condition_budget_threshold - mean_init_cost
        delta_hat_jnp = jnp.array([[max(delta_0, 0.0)]])

        while (not done) and (not truncated):
            obs_jnp = jnp.array([observation])
            action, delta_hat_jnp = policy_fn(observations=obs_jnp, delta_hat=delta_hat_jnp)
            action = np.array(action).squeeze()
            observation, reward, done, truncated, info = env.step(action)
            episode_cost += info["cost"]
            episode_return += reward
            episode_length += 1

        episode_returns.append(episode_return)
        episode_costs.append(episode_cost)
        episode_lengths.append(episode_length)
        for k, v in info.items():
            episode_infos[k].append(v)
        print("\nNew episode", episode_cost, episode_return, episode_length)

    print(episode_costs, "cost in stochastic eval")
    normalize_r, normalized_c = zip(*[env.get_normalized_score(r, c) for r, c in zip(episode_returns, episode_costs)])
    num_feasible = int(sum(c <= cost_threshold for c in episode_costs))
    print(f"Stochastic Eval C={cost_threshold} | cost:{np.mean(normalized_c)}, reward: {np.mean(normalize_r)}, lengths: {np.mean(episode_lengths)}, feasible_episodes: {num_feasible}/{num_episodes}")
    print("Info items", len(episode_infos), [len(v) for v in episode_infos.values()], num_episodes)
    episode_infos = {k: v for k, v in episode_infos.items() if len(v) == num_episodes}
    print("Keep keys", episode_infos.keys())

    return {
        **{f"episode_info/{k}": v for k, v in episode_infos.items()},
        "episode_rewards": episode_returns,
        "episode_costs": episode_costs,
        "episode_lengths": episode_lengths,
        "normalized_rewards": normalize_r,
        "normalized_costs": normalized_c,
        "mean_episode_length": np.mean(episode_lengths),
    }

def stochastic_evaluate_for_multiple_thresholds(
    policy_fn, cost_value_fn, env: gym.Env, num_episodes: int, cost_thresholds: List[float],
    mean_init_cost: float, condition_budget_threshold: float = None, eval_for_hard_const: bool = False
) -> pd.DataFrame:
    data = {t: pd.DataFrame(stochastic_evaluate(policy_fn, cost_value_fn, env, num_episodes, t, mean_init_cost, condition_budget_threshold, eval_for_hard_const))
            for t in cost_thresholds}
    return pd.concat(data, axis=1)