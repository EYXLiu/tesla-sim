
import torch
import torch.nn as nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=43, action_dim=11):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh()
        )

        self.actor_mean = nn.Linear(128, action_dim)
        self.critic = nn.Linear(128, 1)

        self.log_std = nn.Parameter(
            torch.full((action_dim,), -0.5)
        )

    def get_value(self, obs):
        features = self.backbone(obs)
        return self.critic(features).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        features = self.backbone(obs)

        mean = self.actor_mean(features)
        std = self.log_std.exp().expand_as(mean)

        distribution = Normal(mean, std)

        if action is None:
            raw_action = distribution.sample()
        else:
            raw_action = action

        log_prob = distribution.log_prob(raw_action).sum(-1)
        entropy = distribution.entropy().sum(-1)

        value = self.critic(features).squeeze(-1)

        return (
            torch.tanh(raw_action),
            log_prob,
            entropy,
            value,
            raw_action
        )
