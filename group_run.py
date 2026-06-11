import os
import sys
import numpy as np
import wandb
# pyrefly: ignore [missing-import]
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict
import json
import time
from collections import defaultdict
from typing import Tuple, Union, Optional, List, Dict

# Add current and parent directories to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path = list(dict.fromkeys(sys.path + [current_dir, parent_dir]))

from sweep_utils import (
    run_group_experiment, 
    FULL_ENV_GROUP_ENVS, BCRL_PILOT_ENV_GROUP_ENVS
)

import bcrl_stochastic as trainer
import bcrl_stochastic_cache as cache_trainer

# IQLGroupConfig extends trainer.IQLConfig to include ablation/sweep parameters

class IQLGroupConfig(trainer.IQLConfig):
    # Synchronized defaults from ablation_sweep_generator.py
    expert_traj_num: int = 200
    few_traj_num: int = 2
    feasible_expert: bool = True
    threshold: float = 0.5
    early_stop_threshold: float = 0.5
    
    # Group execution fields
    env_group: str = "SafetyGym"
    mode: str = "full" 
    project: str = "Scratchpad"
    tag: str = "sync"
    top_k_params: Optional[str] = None
    
    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    @classmethod
    def from_cli(cls):
        # Args containing -- so we have to clean this up
        raw_conf = OmegaConf.from_cli()
        conf_dict = OmegaConf.to_container(raw_conf, resolve=True)
        config = {k.lstrip('-'): v for k, v in conf_dict.items()}
        
        # Filter for known fields to be robust against extra CLI args
        field_names = set(cls.model_fields.keys())
        filtered_config = {k: v for k, v in config.items() if k in field_names}
        
        # Instantiate and run the top-k unpacker
        instance = cls(**config)
        return instance.unpack_top_k_params()

    def unpack_top_k_params(self) -> "IQLGroupConfig":
        if not self.top_k_params:
            return self
        overrides = json.loads(self.top_k_params)
        field_names = set(getattr(self, "model_fields", getattr(self, "__fields__", {})))
        updates = {k: v for k, v in overrides.items() if k in field_names}
        return self.model_copy(update=updates) if hasattr(self, "model_copy") else self.copy(update=updates)

def run_for_config(config: IQLGroupConfig):
    config.use_wandb = False
    log_dir = cache_trainer.get_log_dir(config)
    model_exists = os.path.exists(os.path.join(log_dir, "model_last.pt"))
    if model_exists:
        print(f"Cached model found for {config.env_name}, running eval...")
        try:
            results = cache_trainer.run_for_config(config)
            if results is not None:
                return {"feasible_reward": float(results["feasible_reward"])}
        except Exception as error:
            print(f"Cache eval failed for {config.env_name}: {error}, falling back to training.")
    print(f"Starting BCAP training for {config.env_name}...")
    try:
        results = trainer.run_for_config(config)
        feasible_reward = results["feasible_reward"]
        return {"feasible_reward": feasible_reward.item()}
    except Exception as error:
        print(f"BCRL Run failed for {config.env_name}: {error}")
        return None

# seed_list = [2169, 3874, 1587]
seed_list = [2169]

def run_experiment(config: IQLGroupConfig):
    config.early_stop_threshold = -2 if config.reward_type == "01-label" else -0.5 # "01-label" not guaranteed to be safe, we prune to be efficient during hyperparameter search while avoiding selection bias

    run_group_experiment(
        config=config,
        env_map=BCRL_PILOT_ENV_GROUP_ENVS if config.mode == "pilot" else FULL_ENV_GROUP_ENVS,
        seed_list=seed_list,
        run_func=run_for_config,
        name_prefix=f"bcrl-{config.tag}",
        early_stop_metric="feasible_reward",
        early_stop_threshold=config.early_stop_threshold
    )

if __name__ == "__main__":
    config = IQLGroupConfig.from_cli()
    run_experiment(config)