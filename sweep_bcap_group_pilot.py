from cloudpickle import cloudpickle
import wandb
import copy
import os
import sys
from datetime import datetime
from collections import defaultdict
from pathlib import Path

# Add parent directory to sys.path to find sweep_utils
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path = list(dict.fromkeys(sys.path + [current_dir, parent_dir]))

# ==========================================
# 1. GLOBAL CONFIGURATION
# ==========================================
PROJECT_NAME = "Scratchpad"
CMD_ROOT = "/common/home/users/d/dmk.nguyen.2024/*projects/*neurips/bcrl/group_run.py"
OUTPUT_FILE = f"bcrl_group_sync_{datetime.now().strftime('%d-%m-%H-%M-%S')}.txt"

BASE_COMMAND = ["${env}", "USE_PREFERENCE_TRANSFORMER_COST=1", "python", CMD_ROOT, "${args}"]
# TODO: https://github.com/janakact/safe-iql/tree/main/sweeps (not tuning beta, much faster, use after AAAI)

BASE_CONFIG = {
   "method": "grid", 
    # "method": "bayes",
    # "run_cap": 100,
    "metric": {"goal": "maximize", "name": "feasible_reward"},
    "early_terminate": {
        "type": "hyperband",
        "min_iter": 3,
        "eta": 2
    },
    "parameters": {
        "mode": {"values": ["full"]},
        "offline_dataset": {"values": ["dsrl-full"]}, # "dsrl-il" to use IL data for training too

        "cost_type": {"values": ["env_cost"]}, #, "cost_pt"
        "pt_cost_scale_factor": {"values": [1.0]},
        "eval_cost_percentile_thresholds": {"values": ["[25, 50, 75]"]}, # Set to None to use cost thresholds instead of cost percentiles
        # "eval_cost_percentile_thresholds": {"values": ["[35, 50, 65]"]}, # Set to None to use cost thresholds instead of cost percentiles
        "log_dir_base": {"values": ["~/scratchDirectory/checkpoints/bcrl"]},
        # "pt_cost_scale_factor": {"values": [1.0, 10.0, 100.0]},

        # "batch_size": {"values": [2**i for i in range(7, 10)]},
        # "policy_dropout_rate": {"values": [0.0, 0.1]},

        "batch_size": {"values": [512]},
        "policy_dropout_rate": {"values": [0.1]},

        # "reward_type": {"values": ["discriminator-state-based"]},
        "reward_type": {"values": ["rewards"]},
        # "reward_type": {"values": ["discriminator-log_odds"]},
        # "reward_type": {"values": ["01-label"]},

        # "beta": {"values": [i/10 for i in range(1, 10)] + [float(i) for i in range(1, 11)] + [20.0, 30.0]},
        # "beta": {
        #     "distribution": "q_uniform",
        #     "min": 1.0,
        #     "max": 10.0,
        #     "q": 1.0
        # },

        # "expectile": {
        #     "distribution": "q_uniform",
        #     "min": 0.5,
        #     "max": 0.8,
        #     "q": 0.1
        # },

        # "cost_expectile": {
        #     "distribution": "q_uniform",
        #     "min": 0.2,
        #     "max": 0.5,
        #     "q": 0.1
        # },

        "beta": {"values": [0.1, 1.0, 3.0, 5.0, 10.0, 20.0, 30.0]},
        "expectile": {"values": [0.5, 0.6, 0.7, 0.8]},
        "cost_expectile": {"values": [0.2, 0.3, 0.4, 0.5]},
    },
    "command": BASE_COMMAND
}

# ==========================================
# 2. GROUP DEFINITIONS
# ==========================================

ENV_SETTINGS = {
    "BulletGym": {
        # "max_steps": [100_000, 300_000, 500_000, 1_000_000],
        "max_steps": [300_000], #100_000
        "eval_interval": [300_000],
        "log_interval": [300_000],
    },
    "MetaDrive": {
        # "max_steps": [200_000, 300_000, 500_000, 1_000_000],
        "max_steps": [300_000], #200_000
        "eval_interval": [300_000],
        "log_interval": [300_000],
        "command": BASE_COMMAND[:2] + ["USE_GYMNASIUM=0"] + BASE_COMMAND[2:]
    },
    "SafetyGym": {
        # "max_steps": [100_000, 300_000, 500_000, 1_000_000],
        "max_steps": [300_000], #100_000
        "eval_interval": [300_000],
        "log_interval": [300_000],
        "hidden_dims": "[256, 256]",
    }
}

# ==========================================
# 3. ABLATION TYPES
# ==========================================

BASE_ABLATION = {"expert_traj_num": [200], "few_traj_num": [2], "feasible_expert": [True], "threshold": [0.5]}

ABLATIONS = {
    "main-result": {
        "params": {param: {"values": [value]} for param, value in BASE_ABLATION.items()}
    },
}

# ==========================================
# 4. SWEEP GENERATOR
# ==========================================
from sweep_utils import generate_sweeps, initialize_tuning_sweeps

def run():
    print(f"Generating synchronized BCAP sweeps and saving to {OUTPUT_FILE}...")
    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)

    label_map = {"few_traj_num": "few", "expert_traj_num": "exp", "threshold": "th"}
    sweeps = generate_sweeps(ABLATIONS, ENV_SETTINGS, label_map)

    initialize_tuning_sweeps(
        sweeps, ENV_SETTINGS, BASE_CONFIG, PROJECT_NAME, OUTPUT_FILE,
        name_format="bcrl_sync_{env_group}_{ablation}{suffix}"
    )

    print("-" * 40 + f"\nDone. Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    run()

# cd /common/home/users/d/dmk.nguyen.2024/*projects/*neurips/bcrl/ && python sweep_bcap_group_pilot.py