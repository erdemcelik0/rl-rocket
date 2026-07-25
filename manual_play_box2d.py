"""Play the Box2D-based rocket landing game yourself with the keyboard.

Controls:
  UP / SPACE   - main engine (thrust)
  LEFT         - fire left/right side thruster (pushes the craft)
  RIGHT        - fire the opposite side thruster
  R            - reset early
  ESC / close window - quit
"""

import argparse

import numpy as np
import pygame

from box2d_env import RocketLanderBox2D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wind-power", type=float, default=10.0)
    parser.add_argument("--turbulence-power", type=float, default=1.5)
    args = parser.parse_args()

    env = RocketLanderBox2D(
        render_mode="human",
        wind_power=args.wind_power,
        turbulence_power=args.turbulence_power,
    )
    obs, _ = env.reset()
    env.render()

    total_reward = 0.0
    episode = 1
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        keys = pygame.key.get_pressed()
        if not running or keys[pygame.K_ESCAPE]:
            break

        main_engine = 1.0 if (keys[pygame.K_UP] or keys[pygame.K_SPACE]) else -1.0
        side = 0.0
        if keys[pygame.K_LEFT]:
            side = -1.0
        if keys[pygame.K_RIGHT]:
            side = 1.0

        action = np.array([main_engine, side], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        env.render()

        if keys[pygame.K_r] or terminated or truncated:
            outcome = "LANDED!" if (terminated and reward >= 100) else "done"
            print(f"Episode {episode}: {outcome}, total reward={total_reward:.1f}")
            episode += 1
            total_reward = 0.0
            obs, _ = env.reset()

    env.close()


if __name__ == "__main__":
    main()
