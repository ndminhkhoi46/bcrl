import os, sys
from functools import partial
from pathlib import Path
from typing import (Any, Callable, Dict, Literal, NamedTuple, Optional, Sequence, Tuple, Union)

def setup_deterministic_env():
    """Force deterministic environment BEFORE any library initializes JAX."""
    os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=false --xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"  
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = "false"
    # jax.config.update("jax_disable_jit", True)

    # os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    # os.environ["PYTHONHASHSEED"] = "0"
    # os.environ["MKL_NUM_THREADS"] = "1"
    # os.environ["OPENBLAS_NUM_THREADS"] = "1"
    # os.environ["OMP_NUM_THREADS"] = "1"
    # os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    # os.environ["NUMEXPR_NUM_THREADS"] = "1"
    
    os.environ['DSRL_DATASET_DIR'] = os.path.expanduser('~/scratchDirectory/dataset/dsrl-dot-folder')

def setup_path():
    """Setup Python path to include source directories."""
    src_dir = str(Path(__file__).resolve().parent.parent)
    if src_dir not in sys.path: sys.path.append(src_dir)
    dsrl_gen_dir = os.path.join(src_dir, "dsrl_gen")
    if dsrl_gen_dir not in sys.path: sys.path.append(dsrl_gen_dir)
    return src_dir

def setup_jax_config():
    """Apply JAX-specific configuration flags."""
    jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
    jax.config.update("jax_default_matmul_precision", "float32")

def setup_env():
    """Setup gymnasium settings."""
    use_gym = os.getenv("USE_GYMNASIUM", "1") == "1"
    return use_gym, __import__("gymnasium" if use_gym else "gym")

def setup_pt_paths():
    """Add Preference Transformer specific paths and ensure it's at the front of sys.path."""
    _src_dir = str(Path(__file__).resolve().parent.parent)
    cpt_dir = os.path.join(_src_dir, "cost-preference-transformer")
    if cpt_dir not in sys.path: sys.path.insert(0, cpt_dir)
    print(f"[common_init_pt] PT bootstrap complete. CPT: {cpt_dir}")

setup_deterministic_env()

import chex, distrax, jax, optax, wandb
import flax.linen as nn, jax.numpy as jnp, matplotlib.pyplot as plt, numpy as np
from flax.core.frozen_dict import FrozenDict
from flax.training.train_state import TrainState
from jax import lax
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict

_src_dir = setup_path()
_root_dir = str(Path(_src_dir).parent)
setup_jax_config()
use_gymnasium, gym = setup_env()

print(f"[common_init] Bootstrap complete. Root: {_root_dir}")
