"""Versioned model and optimizer checkpoints, written at complete update boundaries."""

import hashlib
import os
from pathlib import Path

import torch

from training.ippo.model import ACTION_SIZES, ActorCritic
from training.skygrid_env import (
    ENCODING_VERSION, ENVIRONMENT_VERSION, FEATURE_COUNT, GLOBAL_STATE_COUNT, POLICY_VERSION,
)


CONTRACT = {
    "algorithm": "ippo", "model_version": 1, "policy_version": POLICY_VERSION,
    "environment_version": ENVIRONMENT_VERSION, "encoding_version": ENCODING_VERSION,
    "reward_version": 1, "feature_count": FEATURE_COUNT, "action_sizes": ACTION_SIZES,
}
MAPPO_CONTRACT = {
    **CONTRACT, "algorithm": "mappo", "global_state_count": GLOBAL_STATE_COUNT,
    "critic_input": ("local", "global"), "critic_features": FEATURE_COUNT + GLOBAL_STATE_COUNT,
}
CONTRACTS = {"ippo": CONTRACT, "mappo": MAPPO_CONTRACT}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_checkpoint(path, *, model, optimizer, config, progress, env_hash):
    device = next(model.parameters()).device
    algorithm = "mappo" if model.centralized else "ippo"
    if config.get("algorithm", "ippo") != algorithm:
        raise ValueError("configuration and critic architecture disagree")
    state = {
        "contract": CONTRACTS[algorithm], "config": config, "progress": progress,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(), "device": device.type,
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__), "env_sha256": env_hash,
    }
    # A failed write must not replace the last successfully completed update.
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = state.get("config") if isinstance(state, dict) else None
    algorithm = config.get("algorithm", "ippo") if isinstance(config, dict) else None
    if algorithm not in ("ippo", "mappo") or state.get("contract") != CONTRACTS[algorithm]:
        raise ValueError("checkpoint is incompatible with this SkyGrid PPO model or encoding")
    return state


def load_policy(path, device="cpu"):
    """Restore for inference without consuming the training process's random sequence."""
    state = read_checkpoint(path)
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(state["config"]["hidden_size"],
                            centralized=state["contract"]["algorithm"] == "mappo")
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def resume_training(state, model, optimizer, env_hash):
    device = next(model.parameters()).device
    if model.centralized != (state["contract"]["algorithm"] == "mappo"):
        raise ValueError("cannot resume with a different critic architecture")
    if state["env_sha256"] != env_hash:
        raise ValueError("simulator differs from the training checkpoint")
    if state["device"] != device.type or state["torch_version"] != str(torch.__version__):
        raise ValueError("resume requires the original PyTorch version and device type")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return dict(state["progress"])
