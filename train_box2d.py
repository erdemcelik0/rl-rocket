"""Train a rocket-landing agent on the Box2D-based environment with PPO."""

import argparse
import math

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback

from box2d_env import (
    RocketLanderBox2D,
    DEFAULT_GRAVITY_RANGE,
    EASY_ANGLE_MAX,
    EASY_GRAVITY_RANGE,
    EASY_TIME_PENALTY_SCALE,
    TIME_PENALTY_SCALE,
)


def _lerp(low, high, frac):
    return low + max(0.0, min(frac, 1.0)) * (high - low)


class CurriculumCallback(BaseCallback):
    """Widens spawn-angle and gravity randomization from easy to full
    difficulty over the first `ramp_fraction` of training, instead of
    handing a from-scratch policy the hardest settings immediately.
    The eval env is left at full difficulty throughout, so EvalCallback's
    numbers track true progress against the real target task.

    The time penalty is ramped on a separate, later schedule
    (time_ramp_start .. time_ramp_end): kept low while the agent is still
    learning to land at all, then increased once landing is established, to
    push it toward doing so faster without teaching rushed crashes early.
    """

    def __init__(
        self,
        total_timesteps,
        ramp_fraction=0.7,
        time_ramp_start=0.5,
        time_ramp_end=0.9,
        update_every=20_000,
        verbose=1,
    ):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.ramp_fraction = ramp_fraction
        self.time_ramp_start = time_ramp_start
        self.time_ramp_end = time_ramp_end
        self.update_every = update_every
        self._last_update = -update_every

    def _on_step(self):
        if self.num_timesteps - self._last_update < self.update_every:
            return True
        self._last_update = self.num_timesteps

        t = self.num_timesteps / self.total_timesteps
        progress = min(t / self.ramp_fraction, 1.0)
        time_progress = (t - self.time_ramp_start) / (self.time_ramp_end - self.time_ramp_start)

        angle_max = _lerp(EASY_ANGLE_MAX, math.pi / 2, progress)
        grav_lo = _lerp(EASY_GRAVITY_RANGE[0], DEFAULT_GRAVITY_RANGE[0], progress)
        grav_hi = _lerp(EASY_GRAVITY_RANGE[1], DEFAULT_GRAVITY_RANGE[1], progress)
        time_penalty_scale = _lerp(EASY_TIME_PENALTY_SCALE, TIME_PENALTY_SCALE, time_progress)

        self.training_env.env_method(
            "set_difficulty",
            angle_max=angle_max,
            gravity_range=(grav_lo, grav_hi),
            time_penalty_scale=time_penalty_scale,
        )
        if self.verbose:
            deg = math.degrees(angle_max)
            print(
                f"[curriculum] step={self.num_timesteps} progress={progress:.2f} "
                f"angle_max=+-{deg:.0f}deg gravity=({grav_lo:.1f},{grav_hi:.1f}) "
                f"time_penalty={time_penalty_scale:.1f}"
            )
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--wind-power", type=float, default=10.0)
    parser.add_argument("--turbulence-power", type=float, default=1.5)
    parser.add_argument("--out", type=str, default="models/ppo_box2d")
    parser.add_argument(
        "--checkpoint-interval", type=int, default=100_000,
        help="Save a numbered checkpoint every N total timesteps, for comparing training stages later.",
    )
    parser.add_argument(
        "--continue-from", type=str, default=None,
        help="Path to an existing model .zip to continue training (fine-tune) instead of starting fresh.",
    )
    parser.add_argument(
        "--fixed-gravity", type=float, default=None,
        help="If set, use this constant gravity magnitude (e.g. 9.81) for every episode instead of randomizing it.",
    )
    parser.add_argument(
        "--no-curriculum", action="store_true",
        help="Skip the difficulty/time-penalty ramp-up; train at full/fixed settings from step 0. "
             "Use this when fine-tuning an already-trained model rather than starting from scratch.",
    )
    args = parser.parse_args()

    env_cls = RocketLanderBox2D

    # Measured empirically for this setup: env stepping is CPU/Python bound
    # (Box2D itself is cheap), and PyTorch's default multi-threading adds
    # more overhead than benefit for a tiny 64x64 MLP -- single-threaded is
    # ~10% faster here. SubprocVecEnv was also tried and was slower (IPC
    # overhead exceeds the per-step physics cost), so we stick with the
    # default sequential DummyVecEnv and just widen it (n_envs 8 -> 16).
    torch.set_num_threads(1)

    # A fixed gravity is just a zero-width randomization range -- reset()
    # already does `rng.uniform(*gravity_range)`, which returns exactly the
    # single value when low == high.
    target_gravity_range = (
        (-abs(args.fixed_gravity), -abs(args.fixed_gravity))
        if args.fixed_gravity is not None
        else DEFAULT_GRAVITY_RANGE
    )

    # gravity_range is part of common_kwargs (not just the training-only
    # overrides) so the eval env -- the real target task -- also uses the
    # fixed gravity, not the randomized default.
    common_kwargs = {
        "wind_power": args.wind_power,
        "turbulence_power": args.turbulence_power,
        "gravity_range": target_gravity_range,
    }

    if args.no_curriculum:
        # Fine-tuning an already-trained model: start at full/fixed
        # settings immediately instead of re-running the easy->hard ramp.
        train_env_kwargs = {
            **common_kwargs,
            "angle_max": math.pi / 2,
            "time_penalty_scale": TIME_PENALTY_SCALE,
        }
    else:
        # Training envs start at easy difficulty; CurriculumCallback widens
        # them toward the full defaults as training progresses.
        train_env_kwargs = {
            **common_kwargs,
            "angle_max": EASY_ANGLE_MAX,
            "gravity_range": EASY_GRAVITY_RANGE if args.fixed_gravity is None else target_gravity_range,
            "time_penalty_scale": EASY_TIME_PENALTY_SCALE,
        }

    train_env = make_vec_env(env_cls, n_envs=args.n_envs, env_kwargs=train_env_kwargs)
    # The eval env stays at full (or fixed) difficulty throughout -- that's
    # the real target task -- so EvalCallback's numbers track true progress.
    eval_env = make_vec_env(env_cls, n_envs=1, env_kwargs=common_kwargs)

    if args.continue_from:
        model = PPO.load(args.continue_from, env=train_env)
        print(f"Continuing training from {args.continue_from}")
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            n_steps=1024,
            batch_size=256,
            gamma=0.999,
            learning_rate=3e-4,
            ent_coef=0.001,
            tensorboard_log="tb_logs",
        )

    # n_eval_episodes trimmed from 10 to 5: full eval episodes are model
    # inference + env stepping too, and were adding up to a non-trivial
    # fraction of total wall-clock time at the old setting.
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=args.out,
        log_path=args.out,
        eval_freq=10_000,
        n_eval_episodes=5,
        deterministic=True,
    )

    # save_freq counts calls to _on_step, which fire once per rollout step
    # across the whole vec env batch (i.e. every n_envs timesteps), so divide
    # the desired total-timestep interval by n_envs.
    checkpoint_cb = CheckpointCallback(
        save_freq=max(args.checkpoint_interval // args.n_envs, 1),
        save_path=f"{args.out}/checkpoints",
        name_prefix="ckpt",
    )

    callbacks = [eval_cb, checkpoint_cb]
    if not args.no_curriculum:
        callbacks.append(CurriculumCallback(total_timesteps=args.timesteps))

    model.learn(
        total_timesteps=args.timesteps,
        callback=CallbackList(callbacks),
        progress_bar=True,
        reset_num_timesteps=args.continue_from is None,
    )
    model.save(f"{args.out}/final_model")
    print(f"Saved: {args.out}/final_model.zip")


if __name__ == "__main__":
    main()
