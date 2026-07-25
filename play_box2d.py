"""Watch a trained agent land the rocket, with a live sidebar dashboard
showing the action it is taking, fuel, wind, gravity, and training info.
"""

import argparse

import pygame
from stable_baselines3 import PPO

from box2d_env import RocketLanderBox2D
import dashboard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/ppo_box2d/final_model")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--wind-power", type=float, default=0.0)
    parser.add_argument("--turbulence-power", type=float, default=1.5)
    parser.add_argument(
        "--fixed-gravity", type=float, default=9.81,
        help="Constant gravity magnitude. Matches how the current model was fine-tuned; pass 0 to fall back to randomized gravity.",
    )
    args = parser.parse_args()

    model = PPO.load(args.model)

    gravity_range = (
        (-abs(args.fixed_gravity), -abs(args.fixed_gravity))
        if args.fixed_gravity
        else None
    )
    env_kwargs = {
        "render_mode": "human",
        "wind_power": args.wind_power,
        "turbulence_power": args.turbulence_power,
    }
    if gravity_range is not None:
        env_kwargs["gravity_range"] = gravity_range

    env = RocketLanderBox2D(**env_kwargs)

    screen, font, font_bold = dashboard.make_window()
    # Hand our own (wider) window to the env so it renders into the left
    # VIEWPORT_W x VIEWPORT_H region instead of creating its own window.
    env.screen = screen
    env.clock = pygame.time.Clock()

    trained_steps = getattr(model, "num_timesteps", None)

    for ep in range(args.episodes):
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
                trained_steps, ep + 1, args.episodes, step_count, total_reward,
            )

        outcome = "LANDED" if (terminated and reward >= 100) else "CRASHED"
        print(f"Episode {ep + 1}: {outcome}, total reward={total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    main()
