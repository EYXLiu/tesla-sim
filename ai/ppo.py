
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from network import ActorCritic
from buffer import RolloutBuffer


class PPO:
    def __init__(
        self,
        obs_dim=43,
        action_dim=11,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        epochs=10,
        batch_size=64
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.batch_size = batch_size

        self.device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.network = ActorCritic(
            obs_dim, action_dim
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=lr
        )

        self.buffer = RolloutBuffer()

    @torch.no_grad()
    def act(self, observations):

        obs = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device
        )

        actions, log_probs, _, values, raw_actions = (
            self.network.get_action_and_value(obs)
        )

        return (
            actions.cpu().numpy(),
            raw_actions.cpu().numpy(),
            log_probs.cpu().numpy(),
            values.cpu().numpy()
        )

    
    def update(self, last_observations, last_dones):
        b_obs = torch.as_tensor(
            np.asarray(self.buffer.observations),
            dtype=torch.float32,
            device=self.device
        )

        b_actions = torch.as_tensor(
            np.asarray(self.buffer.actions),
            dtype=torch.float32,
            device=self.device
        )

        b_log_probs = torch.as_tensor(
            np.asarray(self.buffer.log_probs),
            dtype=torch.float32,
            device=self.device
        )

        rewards = np.asarray(
            self.buffer.rewards,
            dtype=np.float32
        )

        dones = np.asarray(
            self.buffer.dones,
            dtype=np.float32
        )

        values = np.asarray(
            self.buffer.values,
            dtype=np.float32
        )

        # Shapes:
        # observations: [T, 64, 43]
        # actions:      [T, 64, 8]
        # rewards:      [T, 64]

        with torch.no_grad():

            next_obs = torch.as_tensor(
                last_observations,
                dtype=torch.float32,
                device=self.device
            )

            next_values = self.network.get_value(
                next_obs
            ).cpu().numpy()

        advantages = np.zeros_like(rewards)

        last_gae = np.zeros(rewards.shape[1], dtype=np.float32)

        last_dones = np.asarray(
            last_dones,
            dtype=np.float32
        )

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - last_dones
                next_value = next_values

            else:
                next_non_terminal = 1.0 - dones[t]
                next_value = values[t + 1]

            delta = (
                rewards[t]
                + self.gamma * next_value * next_non_terminal
                - values[t]
            )

            last_gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * next_non_terminal
                * last_gae
            )

            advantages[t] = last_gae

        returns = advantages + values

        b_obs = b_obs.reshape(-1, b_obs.shape[-1])
        b_actions = b_actions.reshape(-1, b_actions.shape[-1])
        b_log_probs = b_log_probs.reshape(-1)

        b_advantages = torch.as_tensor(
            advantages.reshape(-1),
            dtype=torch.float32,
            device=self.device
        )

        b_returns = torch.as_tensor(
            returns.reshape(-1),
            dtype=torch.float32,
            device=self.device
        )

        batch_size = len(b_obs)

        for _ in range(self.epochs):

            indices = np.random.permutation(batch_size)

            for start in range(0, batch_size, self.batch_size):

                batch_indices = indices[
                    start:start + self.batch_size
                ]

                _, new_log_probs, entropy, new_values, _ = (
                    self.network.get_action_and_value(
                        b_obs[batch_indices],
                        b_actions[batch_indices]
                    )
                )

                log_ratio = (
                    new_log_probs - b_log_probs[batch_indices]
                )

                ratio = log_ratio.exp()

                adv = b_advantages[batch_indices]

                adv = (
                    (adv - adv.mean())
                    / (adv.std(unbiased=False) + 1e-8)
                )

                policy_loss_1 = -adv * ratio

                policy_loss_2 = -adv * torch.clamp(
                    ratio,
                    1 - self.clip_eps,
                    1 + self.clip_eps
                )

                policy_loss = torch.maximum(
                    policy_loss_1,
                    policy_loss_2
                ).mean()

                value_loss = 0.5 * (
                    new_values - b_returns[batch_indices]
                ).pow(2).mean()

                entropy_loss = entropy.mean()

                loss = (
                    policy_loss
                    + 0.5 * value_loss
                    - 0.01 * entropy_loss
                )

                self.optimizer.zero_grad()

                loss.backward()

                nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    0.5
                )

                self.optimizer.step()

        self.buffer.clear()

    def save(self, path):
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict()
        }, path)
