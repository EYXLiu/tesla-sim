import numpy as np
from torch.utils.tensorboard import SummaryWriter

from godot_env import RocketCarEnvironment
from ppo import PPO
import os
import time

os.makedirs("models", exist_ok=True)

SAVE_INTERVAL = 100

# config

NUM_ENVS = 64

ROLLOUT_STEPS = 1024
TOTAL_STEPS = 1_000_000
MAX_EPISODE_STEPS = 225

env = RocketCarEnvironment()

agent = PPO(
    obs_dim=43,
    action_dim=11,
    batch_size=NUM_ENVS
)

writer = SummaryWriter("runs/rocket_car_ppo")

# tracking variables

total_steps = 0
update_number = 0

episodes = np.zeros(NUM_ENVS, dtype=np.int32)
episode_steps = np.zeros(NUM_ENVS, dtype=np.int32)

episode_rewards = np.zeros(NUM_ENVS, dtype=np.float32)

episode_altitude_errors = np.zeros(NUM_ENVS, dtype=np.float32)
episode_vertical_speeds = np.zeros(NUM_ENVS, dtype=np.float32)
episode_upright_scores = np.zeros(NUM_ENVS, dtype=np.float32)

completed_rewards = []
completed_lengths = []

failed_episodes = 0
successful_episodes = 0
batch_steps = 0
timeout_episodes = 0

def process_observation(observation):

    # Car state: 19 values
    state = np.concatenate([
        np.array(observation["position"], dtype=np.float32) / 50.0,
        np.array(observation["velocity"], dtype=np.float32) / 10.0,
        np.array(observation["local_velocity"], dtype=np.float32) / 10.0,
        np.array(observation["rotation"], dtype=np.float32) / np.pi,
        np.array(observation["angular_velocity"], dtype=np.float32) / 5.0,
        np.array(observation["up_direction"], dtype=np.float32),
        np.array([observation["altitude_error"] / 20.0])
    ])

    # Goal: 10 values
    goal = np.concatenate([
        np.array(observation["goal_position"], dtype=np.float32) / 50.0,
        np.array(observation["goal_direction"], dtype=np.float32) / 50.0,
        np.array(
            observation["local_goal_direction"],
            dtype=np.float32
        ),
        np.array([observation["goal_distance"] / 50.0])
    ])

    # Surroundings: 14 values
    surroundings = np.array([
        ray["distance"] / 50.0 if isinstance(ray, dict)
        else ray / 50.0
        for ray in observation["surroundings"]
    ], dtype=np.float32)

    result = np.concatenate([
        state,
        goal,
        surroundings
    ])

    assert result.shape == (43,), f"Wrong observation shape: {result.shape}"

    return result.astype(np.float32)

observations = env.reset()

observations = np.array([
    process_observation(obs)
    for obs in observations
], dtype=np.float32)

while total_steps < TOTAL_STEPS:

    last_dones = np.zeros(NUM_ENVS, dtype=bool)

    for rollout_step in range(ROLLOUT_STEPS):

        actions, raw_actions, log_probs, values = (
            agent.act(observations)
        )

        booster_powers = (actions[:, :8] + 1.0) / 2.0

        throttle = (actions[:, 8] + 1.0) / 2.0
        brake = (actions[:, 9] + 1.0) / 2.0
        steering = actions[:, 10]

        action_dicts = []

        for i in range(NUM_ENVS):

            action_dicts.append({
                "rear_left": float(booster_powers[i, 0]),
                "rear_right": float(booster_powers[i, 1]),
                "bottom_rear_left": float(booster_powers[i, 2]),
                "bottom_rear_right": float(booster_powers[i, 3]),
                "bottom_front_left": float(booster_powers[i, 4]),
                "bottom_front_right": float(booster_powers[i, 5]),
                "side_left": float(booster_powers[i, 6]),
                "side_right": float(booster_powers[i, 7]),

                "throttle": float(throttle[i]),
                "brake": float(brake[i]),
                "steering": float(steering[i])
            })

        next_observations, rewards, dones, successes = env.step(
            action_dicts,
            frames=4
        )

        next_observations = np.array([
            process_observation(obs)
            for obs in next_observations
        ], dtype=np.float32)

        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=bool)

        episode_rewards += rewards

        episode_altitude_errors += np.abs(
            next_observations[:, 18] * 20.0
        )

        episode_vertical_speeds += np.abs(
            next_observations[:, 4] * 10.0
        )

        episode_upright_scores += next_observations[:, 16]

        episode_steps += 1

        batch_steps += 1
        timeouts = np.full(NUM_ENVS, batch_steps >= MAX_EPISODE_STEPS)
        if batch_steps >= MAX_EPISODE_STEPS:
            batch_steps = 0

        episode_dones = dones | timeouts

        agent.buffer.add_batch(
            observations,
            raw_actions,
            log_probs,
            rewards,
            episode_dones,
            values
        )

        total_steps += NUM_ENVS

        for i in range(NUM_ENVS):

            if episode_dones[i]:

                episodes[i] += 1

                completed_rewards.append(
                    float(episode_rewards[i])
                )

                completed_lengths.append(
                    int(episode_steps[i])
                )

                if successes[i]:
                    successful_episodes += 1
                    outcome = "SUCCESS"

                elif dones[i]:
                    failed_episodes += 1
                    outcome = "FAILED"

                else:
                    timeout_episodes += 1
                    outcome = "TIMEOUT"

                length = max(int(episode_steps[i]), 1)

                writer.add_scalar(
                    f"Cars/Car_{i}/Episode Reward",
                    episode_rewards[i],
                    episodes[i]
                )

                writer.add_scalar(
                    f"Cars/Car_{i}/Episode Length",
                    episode_steps[i],
                    episodes[i]
                )

                writer.add_scalar(
                    f"Cars/Car_{i}/Failed",
                    int(dones[i]),
                    episodes[i]
                )

                writer.add_scalar(
                    f"Cars/Car_{i}/Mean Altitude Error",
                    episode_altitude_errors[i] / length,
                    episodes[i]
                )

                writer.add_scalar(
                    f"Cars/Car_{i}/Mean Vertical Speed",
                    episode_vertical_speeds[i] / length,
                    episodes[i]
                )

                writer.add_scalar(
                    f"Cars/Car_{i}/Mean Upright Score",
                    episode_upright_scores[i] / length,
                    episodes[i]
                )

                # Clear episode accumulators
                episode_rewards[i] = 0.0
                episode_steps[i] = 0

                episode_altitude_errors[i] = 0.0
                episode_vertical_speeds[i] = 0.0
                episode_upright_scores[i] = 0.0

        completed_rewards = completed_rewards[-100:]
        completed_lengths = completed_lengths[-100:]

        finished_indices = np.where(episode_dones)[0]

        if len(finished_indices) > 0:

            reset_observations = env.reset_indices(
                finished_indices.tolist()
            )

            for j, car_index in enumerate(finished_indices):

                next_observations[car_index] = process_observation(
                    reset_observations[j]
                )

        observations = next_observations
        last_dones = episode_dones.copy()

        if total_steps >= TOTAL_STEPS:
            break

    update_number += 1

    print("updating...", flush=True)
    start = time.time()
    agent.update(observations, last_dones)
    print(f"update took {time.time() - start:.1f}s", flush=True)
    
    if update_number % SAVE_INTERVAL == 0:

        save_path = f"models/rocket_car_ppo_{total_steps}.pth"

        agent.save(save_path)

        print(f"[SAVED] Model checkpoint: {save_path}")

    total_completed = successful_episodes + failed_episodes + timeout_episodes

    recent_mean_reward = (
        np.mean(completed_rewards)
        if completed_rewards else 0.0
    )

    recent_mean_length = (
        np.mean(completed_lengths)
        if completed_lengths else 0.0
    )

    success_rate = (
        successful_episodes / max(total_completed, 1)
    )

    failure_rate = (
        failed_episodes / max(total_completed, 1)
    )

    writer.add_scalar(
        "Training/Total Steps",
        total_steps,
        update_number
    )

    writer.add_scalar(
        "Training/Total Episodes",
        total_completed,
        update_number
    )

    writer.add_scalar(
        "Training/Recent Mean Reward",
        recent_mean_reward,
        update_number
    )

    writer.add_scalar(
        "Training/Recent Mean Episode Length",
        recent_mean_length,
        update_number
    )

    writer.add_scalar(
        "Training/Success Rate",
        success_rate,
        update_number
    )

    writer.add_scalar(
        "Training/Failure Rate",
        failure_rate,
        update_number
    )

    writer.add_scalar(
        "Training/Total Failures",
        failed_episodes,
        update_number
    )

    writer.add_scalar(
        "Training/Total Successes",
        successful_episodes,
        update_number
    )

    writer.add_scalar(
        "Training/Mean Step Reward",
        np.mean(rewards),
        update_number
    )

    writer.flush()

    print("\n" + "=" * 60)

    print(
        f"UPDATE: {update_number} | "
        f"STEPS: {total_steps}/{TOTAL_STEPS}"
    )

    print(
        f"Total Episodes: {total_completed} | "
        f"Successes: {successful_episodes} | "
        f"Failures: {failed_episodes} | "
        f"Timeouts: {timeout_episodes}"
        
    )

    print(
        f"Recent Mean Reward: {recent_mean_reward:.3f}"
    )

    print(
        f"Recent Mean Length: {recent_mean_length:.1f}"
    )

    print(
        f"Success Rate: {success_rate * 100:.2f}% | "
        f"Failure Rate: {failure_rate * 100:.2f}%"
    )

    print("=" * 60)


env.close()
writer.close()

print("\nTRAINING FINISHED")
print(f"Total steps: {total_steps}")
print(f"Total episodes: {successful_episodes + failed_episodes + timeout_episodes}")

agent.save("models/rocket_car_ppo_final.pth")
print("[SAVED] Final model saved!")
