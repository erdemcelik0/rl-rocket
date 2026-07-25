"""Play several training checkpoints back-to-back in one window, so you can
directly compare how the agent behaved at different stages of training.

Requires train_box2d.py to have been run with checkpoint saving enabled
(the default), which drops numbered snapshots under
<out>/checkpoints/ckpt_<steps>_steps.zip.
"""

import argparse
import glob
import os
import re

import pygame
from stable_baselines3 import PPO

from box2d_env import RocketLanderBox2D
import dashboard


def find_stages(model_dir):
    ckpt_dir = os.path.join(model_dir, "checkpoints")
    paths = glob.glob(os.path.join(ckpt_dir, "ckpt_*_steps.zip"))

    stages = []
    for p in paths:
        m = re.search(r"ckpt_(\d+)_steps\.zip$", p)
        if m:
            stages.append((int(m.group(1)), p))
    stages.sort(key=lambda t: t[0])

    final_path = os.path.join(model_dir, "final_model.zip")
    if os.path.exists(final_path):
        stages.append((None, final_path))  # None steps => trained_steps read from the model itself

    return stages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default="models/ppo_box2d")
    parser.add_argument("--episodes-per-stage", type=int, default=1)
    parser.add_argument("--wind-power", type=float, default=10.0)
    parser.add_argument("--turbulence-power", type=float, default=1.5)
    args = parser.parse_args()

    stages = find_stages(args.model_dir)
    if not stages:
        print(f"No checkpoints found under {args.model_dir}/checkpoints/. "
              f"Train with train_box2d.py first (checkpointing is on by default).")
        return

    env = RocketLanderBox2D(
        render_mode="human",
        wind_power=args.wind_power,
        turbulence_power=args.turbulence_power,
    )

    screen, font, font_bold = dashboard.make_window("rl-rocket - stage comparison")
    env.screen = screen
    env.clock = pygame.time.Clock()

    for stage_idx, (steps_hint, path) in enumerate(stages):
        model = PPO.load(path)
        trained_steps = getattr(model, "num_timesteps", steps_hint)
        label = "final model" if steps_hint is None else f"{steps_hint:,} steps"
        print(f"\n=== Stage {stage_idx + 1}/{len(stages)}: {label} ({os.path.basename(path)}) ===")

        for ep in range(args.episodes_per_stage):
            obs, _ = env.reset()
            done = False
            total_reward = 0.0
            step_count = 0

            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        env.close()
                        return

                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                step_count += 1
                done = terminated or truncated

                env.render()
                dashboard.draw_sidebar(
                    screen, font, font_bold, env,
                    trained_steps, ep + 1, args.episodes_per_stage, step_count, total_reward,
                    stage_label=f"STAGE: {label}",
                )

            outcome = "LANDED" if (terminated and reward >= 100) else "CRASHED"
            print(f"  episode {ep + 1}: {outcome}, total reward={total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    main()
