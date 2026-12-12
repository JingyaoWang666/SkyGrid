"""Shared local actor with an IPPO or MAPPO critic for SkyGrid."""

import math

import torch
from torch import nn

from training.skygrid_env import FEATURE_COUNT, GLOBAL_STATE_COUNT


# The second head stores one row of five logits per possible first move.
ACTION_SIZES = (5, 25, 6)
MASK_SIZE = sum(ACTION_SIZES)


def _mlp(hidden_size, outputs, output_gain, inputs=FEATURE_COUNT):
    layers = nn.Sequential(
        nn.Linear(inputs, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, outputs),
    )
    for layer, gain in zip((layers[0], layers[2], layers[4]),
                           (math.sqrt(2), math.sqrt(2), output_gain)):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    return layers


def _entropy(logp):
    # Masked entries have log p = -inf. Replace them before multiplying by zero.
    return -(logp.exp() * logp.masked_fill(logp.isneginf(), 0)).sum(-1)


class _MaskedActions:
    """p(first, second, attack) = p(first) p(second | first) p(attack)."""

    def __init__(self, logits, masks):
        if logits.ndim != 2 or masks.shape != logits.shape or masks.dtype != torch.bool:
            raise ValueError(f"expected boolean action masks of shape [N, {MASK_SIZE}]")
        first_ok, second_ok, attack_ok = masks.split(ACTION_SIZES, dim=1)
        has_second = second_ok.reshape(-1, 5, 5).any(-1)
        if not (first_ok.any(-1) & attack_ok.any(-1) & (~first_ok | has_second).all(-1)).all():
            raise ValueError("empty action mask for a reachable decision")

        logits = logits.masked_fill(~masks, -torch.inf)
        first, second, attack = logits.split(ACTION_SIZES, dim=1)
        # Unreachable rows can be entirely masked. Give them finite logits before
        # log_softmax. Their probability under the first head is exactly zero.
        second = second.reshape(-1, 5, 5).masked_fill(~first_ok.unsqueeze(-1), 0)
        self.first = first.log_softmax(-1)
        self.second = second.log_softmax(-1)
        self.attack = attack.log_softmax(-1)

    def _conditional(self, first):
        indices = first[:, None, None].expand(-1, 1, 5)
        return self.second.gather(1, indices).squeeze(1)

    def sample(self, deterministic):
        def choose(logp):
            if deterministic or not len(logp):
                return logp.argmax(-1)
            return torch.multinomial(logp.exp(), 1).squeeze(1)

        first = choose(self.first)
        second = choose(self._conditional(first))
        return torch.stack((first, second, choose(self.attack)), dim=1)

    def log_prob(self, actions):
        if actions.shape != (len(self.first), 3) or actions.dtype != torch.long:
            raise ValueError("expected int64 actions of shape [N, 3]")
        first, second, attack = actions.unbind(1)

        def selected(logp, index):
            return logp.gather(1, index[:, None]).squeeze(1)

        return (selected(self.first, first) + selected(self._conditional(first), second)
                + selected(self.attack, attack))

    def entropy(self):
        # Average over *all* reachable second-move rows, even when the stored
        # action picked a different first move. This is the exact joint entropy.
        conditional = (self.first.exp() * _entropy(self.second)).sum(-1)
        return _entropy(self.first) + conditional + _entropy(self.attack)


class ActorCritic(nn.Module):
    """Independent actor and critic MLPs, each shared across all agents."""

    def __init__(self, hidden_size=128, *, centralized=False):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if not isinstance(centralized, bool):
            raise ValueError("centralized must be a boolean")
        self.hidden_size = hidden_size
        self.centralized = centralized
        self.actor = _mlp(hidden_size, MASK_SIZE, 0.01)
        critic_inputs = FEATURE_COUNT + (GLOBAL_STATE_COUNT if centralized else 0)
        self.critic = _mlp(hidden_size, 1, 1.0, critic_inputs)

    def value(self, features, *, global_states=None):
        """Estimate V(o_i) for IPPO or V(o_i, s) for MAPPO."""
        if self.centralized:
            if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
                raise ValueError(f"expected local features of shape [N, {FEATURE_COUNT}]")
            if (not isinstance(global_states, torch.Tensor)
                    or global_states.shape != (len(features), GLOBAL_STATE_COUNT)):
                raise ValueError(f"MAPPO requires global_states of shape [N, {GLOBAL_STATE_COUNT}]")
            if global_states.device != features.device or global_states.dtype != features.dtype:
                raise ValueError("global_states must match local features' device and dtype")
            features = torch.cat((features, global_states), dim=1)
        elif global_states is not None:
            raise ValueError("IPPO does not accept global_states")
        return self.critic(features).squeeze(-1)

    @torch.no_grad()
    def choose_actions(self, features, masks, deterministic=False):
        """Execute the policy using only each agent's local observations and masks."""
        policy = _MaskedActions(self.actor(features), masks)
        actions = policy.sample(deterministic)
        return actions, policy.log_prob(actions)

    @torch.no_grad()
    def act(self, features, masks, deterministic=False, *, global_states=None):
        """Collect actions and value estimates under the current training policy."""
        values = self.value(features, global_states=global_states)
        actions, logp = self.choose_actions(features, masks, deterministic)
        return actions, logp, values

    def evaluate_actions(self, features, masks, actions, *, global_states=None):
        """Re-score stored actions under the current parameters for PPO."""
        values = self.value(features, global_states=global_states)
        policy = _MaskedActions(self.actor(features), masks)
        return policy.log_prob(actions), policy.entropy(), values
