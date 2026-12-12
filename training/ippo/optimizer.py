"""PPO-Clip for a flat batch of decisions made by the shared local policy."""

from dataclasses import dataclass
import math

import torch

from training.skygrid_env import GLOBAL_STATE_COUNT


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 256
    target_kl: float = 0.03  # Zero disables early stopping.

    def __post_init__(self):
        for key in ("epochs", "minibatch_size"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("learning_rate", "clip_ratio", "value_coef", "entropy_coef",
                    "max_grad_norm", "target_kl"):
            value = getattr(self, key)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not 0 < self.clip_ratio < 1:
            raise ValueError("clip_ratio must be between zero and one")
        if not self.learning_rate or not self.max_grad_norm:
            raise ValueError("learning_rate and max_grad_norm must be positive")


def make_optimizer(model, config: PPOConfig):
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)


def _prepare(batch, centralized=False):
    """Detach the behavior policy and normalize once, before shuffling."""
    per_sample = ("old_log_probs", "old_values", "advantages", "returns")
    data = {key: batch[key].detach() for key in ("features", "masks", "actions", *per_sample)}
    if centralized != ("global_states" in batch):
        raise ValueError("global_states required only for a centralized critic")
    if centralized:
        data["global_states"] = batch["global_states"].detach()
        if data["global_states"].shape != (len(data["features"]), GLOBAL_STATE_COUNT):
            raise ValueError("invalid batch shape for global_states")
        if data["global_states"].dtype != data["features"].dtype:
            raise ValueError("global_states must match feature dtype")
    count = data["advantages"].numel()
    if not count:
        raise ValueError("empty rollout")
    for key, x in data.items():
        if x.ndim != (1 if key in per_sample else 2) or x.shape[0] != count:
            raise ValueError(f"invalid batch shape for {key}")
        if x.device != data["features"].device:
            raise ValueError("batch tensors must be on the same device")
    if data["masks"].dtype != torch.bool or data["actions"].dtype != torch.long:
        raise ValueError("expected boolean masks and long actions")
    floating = [data[key] for key in ("features", *per_sample)]
    if centralized:
        floating.append(data["global_states"])
    if not all(t.is_floating_point() for t in floating):
        raise ValueError("features and rollout statistics must be floating point")
    if not torch.stack([torch.isfinite(t).all() for t in floating]).all():
        raise FloatingPointError("non-finite rollout")
    std, mean = torch.std_mean(data["advantages"], unbiased=False)
    data["advantages"] = (data["advantages"] - mean) / std.clamp_min(1e-8)
    return data


def update(model, optimizer, batch, config: PPOConfig) -> dict[str, float]:
    """Optimize the joint action likelihood. Each row is one real agent decision.

    Losses and KL are sample-weighted across evaluated batches, including a batch
    that triggers early stopping. Step and sample counts cover applied updates.
    """
    data = _prepare(batch, getattr(model, "centralized", False))
    returns = data["returns"]
    count = returns.numel()
    variance = returns.double().var(unbiased=False).item()
    residual = (returns.double() - data["old_values"]).var(unbiased=False).item()
    explained = 1 - residual / variance if variance > 0 else 0.0
    metrics = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
    totals = dict.fromkeys(metrics, 0.)
    evaluated = processed = steps = 0
    grad_sum = 0.
    early_stop = False
    model.train()
    for _ in range(config.epochs):
        order = torch.randperm(count, device=returns.device)
        for idx in order.split(config.minibatch_size):
            optimizer.zero_grad(set_to_none=True)
            critic = {"global_states": data["global_states"][idx]} if "global_states" in data else {}
            logp, entropy, values = model.evaluate_actions(
                data["features"][idx], data["masks"][idx], data["actions"][idx], **critic)
            if any(t.shape != idx.shape for t in (logp, entropy, values)):
                raise ValueError("expected one log probability, entropy and value per decision")
            log_ratio = logp - data["old_log_probs"][idx]
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
            advantage = data["advantages"][idx]
            policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
            value_loss = 0.5 * (values - returns[idx]).square().mean()
            entropy = entropy.mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy

            with torch.no_grad():
                kl = (log_ratio.expm1() - log_ratio).mean()
                fraction = (clipped != ratio).float().mean()
                # Copy all diagnostics in a single device-to-host transfer.
                *stats, objective = torch.stack(
                    [policy_loss, value_loss, entropy, kl, fraction, loss]).tolist()
            if not math.isfinite(objective) or not all(math.isfinite(x) for x in stats):
                raise FloatingPointError("non-finite PPO objective")
            current = dict(zip(metrics, stats, strict=True))
            for key, value in current.items():
                totals[key] += value * idx.numel()
            evaluated += idx.numel()
            if config.target_kl and current["approx_kl"] > config.target_kl:
                early_stop = True
                break

            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            grad_sum += norm.item()
            processed += idx.numel()
            steps += 1
        if early_stop:
            break

    return {
        **{key: value / evaluated for key, value in totals.items()},
        "grad_norm": grad_sum / max(steps, 1),
        "optimizer_steps": float(steps),
        "samples_processed": float(processed),
        "early_stop": float(early_stop),
        "explained_variance": explained,
    }
