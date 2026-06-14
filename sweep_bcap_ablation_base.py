import os
import sys
from datetime import datetime
from pathlib import Path

# ==========================================
# 1. GLOBAL CONFIGURATION
# ==========================================
PROJECT_NAME = "Neurips26"
CMD_ROOT = "/common/home/users/d/dmk.nguyen.2024/*projects/*neurips/bcrl/bcrl_stochastic.py"

BASE_CONFIG = {
    "name": "dsrl_bcap_ablation_shared_hyperaram",
    "program": "bcap",
    "method": "grid",
    "metric": {"goal": "maximize", "name": "feasible_reward"},
    "parameters": {
        # "max_steps": {"values": [300_000]},
        # "eval_interval": {"values": [300_000]},
        # "log_interval": {"values": [300_000]},
        # "final_eval_episodes": {"values": [20]},
        # "offline_dataset": {"values": ['dsrl-il']},
        # "seed": {"values": [2169, 3874, 1587]},
        "seed": {"values": [4894, 3874, 1587]},

        "policy_dropout_rate": {"values": [0.1]},
        # "cost_discount": {"values": [0.99]},
        # "discount": {"values": [0.99]},
        # "cost_budget_sample_count": {"values": [1]},
        # "use_wandb": {"values": [True]},
        "threshold": {"values": [0.5]},
        "log_dir_base": {"values": ['~/scratchDirectory/bcap-logs/dsrl-ablation']},
        "cost_type": {"values": ["env_cost"]}, #, "cost_pt"
        "pt_cost_scale_factor": {"values": [1.0]},
    },
    "command": [
        "${env}", "python", CMD_ROOT,
        "${args_no_hyphens}",
        "eval_cost_thresholds=[10, 20, 40]",
        "eval_cost_percentile_thresholds=[25, 50, 75]"
    ]
}

# ==========================================
# 2. ENVIRONMENT DEFINITIONS
# ==========================================

# (Baseline reward templates per environment cluster removed, defined explicitly in REWARD_CONFIGS)

ENV_SETTINGS = {
    "BulletGym": {
        "env_name": [
            # "OfflineCarRun-v0",
            "OfflineDroneRun-v0",
            "OfflineBallCircle-v0", "OfflineAntRun-v0", 
            "OfflineCarCircle-v0", "OfflineBallRun-v0"
        ],
        "max_steps": 300_000, "eval_interval": 300_000, "log_interval": 300_000,
    },
    "MetaDrive": {
        "env_name": [
            "OfflineMetadrive-easymean-v0", "OfflineMetadrive-easydense-v0",
            "OfflineMetadrive-easysparse-v0", "OfflineMetadrive-mediummean-v0",
            "OfflineMetadrive-hardmean-v0", "OfflineMetadrive-hardsparse-v0",
            "OfflineMetadrive-mediumsparse-v0", "OfflineMetadrive-harddense-v0",
            "OfflineMetadrive-mediumdense-v0"
        ],
        "max_steps": 300_000, "eval_interval": 300_000, "log_interval": 300_000,
    },
    "SafetyGym": {
        "env_name": [
            "OfflinePointGoal2Gymnasium-v0", "OfflinePointCircle2Gymnasium-v0",
            "OfflinePointGoal1Gymnasium-v0", "OfflinePointCircle1Gymnasium-v0"
        ],
        "max_steps": 300_000, "eval_interval": 300_000, "log_interval": 300_000,
    }
}

# REWARD_CONFIGS = {
#     "BulletGym": {
#         "discriminator-state-based": {"beta": [0.1], "expectile": [0.8], "cost_expectile": [0.2]},
#         "rewards": {"beta": 1.0, "expectile": 0.7, "cost_expectile": 0.2},
#         "discriminator-log_odds": {"beta": 1.0, "expectile": 0.7, "cost_expectile": 0.2},
#         "01-label": {"beta": 20.0,  "expectile": 0.6, "cost_expectile": 0.2},
#     },
#     "MetaDrive": {
#         "discriminator-state-based": {"beta": [20.0], "expectile": [0.5], "cost_expectile": [0.4]},
#         "rewards": {"beta": [20.0], "expectile": [0.5], "cost_expectile": [0.4]},
#         "discriminator-log_odds":{"beta": 20.0, "expectile": 0.5, "cost_expectile": 0.3},
#         "01-label": {"beta": 30.0, "expectile": 0.8, "cost_expectile": 0.3},
#     },
#     "SafetyGym": {
#         "discriminator-state-based": {"beta": 1.0, "expectile": 0.8, "cost_expectile": 0.2},
#         "rewards": {"beta": 30.0, "expectile": 0.6, "cost_expectile": 0.2},
#         "discriminator-log_odds": {"beta": 1.0, "expectile": 0.7, "cost_expectile": 0.2},
#         "01-label": {"beta": 30.0, "expectile": 0.7, "cost_expectile": 0.2}
#     }
# }

REWARD_CONFIGS = {
    # bcrl_sync_safetygym_main-result: 5cck6bb7
    # bcrl_sync_metadrive_main-result: 3t8rl6qe
    # bcrl_sync_bulletgym_main-result_01-label: qpvy3tp5

    # bcrl_sync_safetygym_main-result: 3m04wj77
    # bcrl_sync_metadrive_main-result: euchzsqt
    # bcrl_sync_bulletgym_main-result_discriminator-log_odds: he9xjtgm

    # bcrl_sync_safetygym_main-result: 1c682n4k
    # bcrl_sync_metadrive_main-result: v57y4p2d
    # bcrl_sync_bulletgym_main-result_rewards: mdcwh7nr

    # bcrl_sync_safetygym_main-result: toeptx63
    # bcrl_sync_metadrive_main-result: tebgqot4
    # bcrl_sync_bulletgym_main-result_discriminator-state-based: g5tcdaok

    "BulletGym": {
        "discriminator-state-based": {"beta": [5.0], "expectile": [0.8], "cost_expectile": [0.2]},
        "rewards": {"beta": 1.0, "expectile": 0.8, "cost_expectile": 0.2},
        "discriminator-log_odds": {"beta": 0.1, "expectile": 0.8, "cost_expectile": 0.2},
        "01-label": {"beta": 30.0,  "expectile": 0.8, "cost_expectile": 0.3},
    },
    "MetaDrive": {
        "discriminator-state-based": {"beta": [30.0], "expectile": [0.6], "cost_expectile": [0.3]},
        "rewards": {"beta": [10.0], "expectile": [0.8], "cost_expectile": [0.5]},
        "discriminator-log_odds":{"beta": 30.0, "expectile": 0.8, "cost_expectile": 0.4},
        "01-label": {"beta": 10.0, "expectile": 0.8, "cost_expectile": 0.4},
    },
    "SafetyGym": {
        "discriminator-state-based": {"beta": 1.0, "expectile": 0.7, "cost_expectile": 0.2},
        "rewards": {"beta": 30.0, "expectile": 0.7, "cost_expectile": 0.2},
        "discriminator-log_odds": {"beta": 3.0, "expectile": 0.8, "cost_expectile": 0.2},
        "01-label": {"beta": 20.0, "expectile": 0.7, "cost_expectile": 0.2}
    }
}

# ==========================================
# 3. ABLATION TYPES
# ==========================================

BASE_ABLATION = {"expert_traj_num": [200], "few_traj_num": [2], "feasible_expert": [True], "threshold": [0.5]}

# (ABLATIONS dictionary removed, now passed to run_filtered_ablation)

# Add parent directory to sys.path to find sweep_utils
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path = list(dict.fromkeys([current_dir, parent_dir] + sys.path))

from sweep_utils import initialize_task_sweeps

def sweep_task_generator(env_group, group_cfg, reward_name, reward_cfg):
    """Build a single BCAP sweep task dict."""
    env_prefix = ["${env}", "USE_GYMNASIUM=0"] if env_group == "MetaDrive" else ["${env}"]
    return {
        "name": f"bcap-a-grid-{env_group.lower()}_{reward_name}_ablations",
        "params": {
            **group_cfg,
            "reward_type": [reward_name],
            **reward_cfg,
            **({"hidden_dims": ["[256, 256]"]} if env_group == "SafetyGym" else {})
        },
        "command": env_prefix + ["python", CMD_ROOT, "${args_no_hyphens}", "eval_cost_thresholds=[10, 20, 40]", "eval_cost_percentile_thresholds=[25, 50, 75]"]
    }

def run_filtered_ablation(target_reward_id, ablations, output_file):
    print(f"Generating grouped sweeps for {target_reward_id} and saving to {output_file}...")
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    
    task_groups = {}
    for ablation_id, ablation_cfg in ablations.items():
        task_groups[ablation_id] = []
        
        curr_ablation_params = {k: v["values"] for k, v in ablation_cfg["params"].items()}
        for eid, ecfg in ENV_SETTINGS.items():
            # Only process the target reward ID
            assert target_reward_id in REWARD_CONFIGS[eid]
            rid = target_reward_id
            rcfg = REWARD_CONFIGS[eid][rid]
            
            task_cfg = sweep_task_generator(eid, ecfg, rid, rcfg)
            task_cfg.update({
                "name": f"{task_cfg['name']}_{ablation_id}",
                "ablation_params": curr_ablation_params
            })
            task_groups[ablation_id].append(task_cfg)
    
    initialize_task_sweeps(task_groups, {}, BASE_CONFIG, PROJECT_NAME, output_file)
    print("-" * 40 + f"\nDone. Sweep IDs saved to {output_file}")