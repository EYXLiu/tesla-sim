
from godot_env import RocketCarEnvironment
import time

env = RocketCarEnvironment()

try:
    observation = env.reset()

    print("Starting position:", observation["position"])

    for i in range(500):

        action = {
            "throttle": 0.0,
            "brake": 0.0,
            "steering": 0.0,

            "rear_left": 0.0,
            "rear_right": 0.0,

            "bottom_rear_left": 0.5,
            "bottom_rear_right": 0.5,
            "bottom_front_left": 0.5,
            "bottom_front_right": 0.5,

            "side_left": 0.0,
            "side_right": 0.0
        }

        observation, reward, done = env.step(action, frames=4)

        print(
            f"Step {i} | "
            f"Height: {observation['position'][1]:.2f} | "
            f"Reward: {reward:.3f}"
        )

        if done:
            print("Episode ended!")
            break

        time.sleep(0.02)

finally:
    env.close()
