# rl-rocket

A reinforcement learning agent that lands a rocket vertically, from a random
position and angle, in turbulent wind and variable gravity — built on top of
Gymnasium's Box2D `LunarLanderContinuous` and trained with PPO
(stable-baselines3).

Think "SpaceX booster landing," simplified to 2D.

![Trained agent landing, with the live sidebar dashboard](assets/landing.gif)

## What makes this more than the stock LunarLander

The stock environment is a decent starting point but has a few properties
that don't hold up for this task, so `box2d_env.py` patches or replaces them:

- **Full 0–100% throttle.** Stock LunarLander can't run its main (or side)
  engine below 50% power — it's either off or already half-blasting. This
  version remaps the same action range to continuous 0–100% control.
- **Landing anywhere pays the same.** The stock reward gives a flat +100 for
  *any* soft touchdown, on the pad or not — its only real requirement is
  that the lander body comes to rest. Here, landing reward falls off
  **quadratically** with distance from the pad center: a small miss costs
  almost nothing, a sloppy landing costs a lot.
- **Fuel is a real, depleting resource** (0–1), consumed proportionally to
  thrust. Run out and the engines go dead for the rest of the episode.
  Total fuel spent is penalized at episode end.
- **Randomized per-episode physics:** gravity and starting angle are drawn
  from a range each episode (or fixed, see `--fixed-gravity`), plus
  Gymnasium's built-in wind/turbulence, turned on.
- **Bigger, taller play area**, spawning higher up, so there's real descent
  to manage instead of a short hop.
- **Extended observation**: the stock 8 values (position, velocity, angle,
  angular velocity, leg contacts) plus fuel remaining, current wind force,
  current gravity, and vertical distance to the terrain directly below —
  the ground isn't flat everywhere, so this matters.
- **A step cap + quadratic time penalty**, so hovering indefinitely isn't
  free — cheap early, steep as the cap approaches.

## Reward design (the short version)

This went through a lot of iteration; the shape that actually worked is a
mix of two things:

1. **Dense, per-step shaping** — the classic potential-based LunarLander
   formula (reward the *change* in distance/velocity/angle-to-pad each
   step). With 300–1000+ step episodes, reward-only-at-the-end made PPO
   unable to tell "nearly landed" from "flailed randomly" — both ended in
   about the same crash penalty, so gradients carried almost no signal.
2. **Structured terminal reward** — crash is a flat penalty; landing is
   scored by quadratic distance-to-pad-center plus a terrain-closeness
   bonus; fuel and time are penalized quadratically. All of it paid out
   once, at episode end.

A **difficulty curriculum** (`CurriculumCallback` in `train_box2d.py`) also
turned out to matter: starting a from-scratch policy directly at the hardest
settings (±90° spawn angle, wide gravity range) trained badly. Ramping
spawn-angle and gravity from easy to full difficulty over the first ~70% of
training, and only ramping up the time penalty in the second half (once
landing itself was already reliable), is what got it to actually converge.

## Quick start

```bash
python -m venv venv
venv/Scripts/pip install -r requirements.txt   # venv/bin/pip on Linux/Mac

# watch the currently trained model land
venv/Scripts/python play_box2d.py

# fly it yourself (arrow keys / space)
venv/Scripts/python manual_play_box2d.py

# train from scratch (curriculum runs automatically)
venv/Scripts/python train_box2d.py --timesteps 10000000

# continue training an existing model, e.g. fine-tuning onto fixed physics
venv/Scripts/python train_box2d.py --continue-from models/ppo_box2d/final_model.zip \
    --fixed-gravity 9.81 --wind-power 0 --no-curriculum --timesteps 1000000
```

## Files

| File | What it does |
|---|---|
| `box2d_env.py` | The environment itself: physics tweaks, observation/action spaces, reward. |
| `train_box2d.py` | PPO training loop, curriculum callback, checkpointing, continuation/fine-tuning flags. |
| `play_box2d.py` | Watch a trained model land, with a live sidebar (thrust, fuel, wind, gravity, training step). |
| `manual_play_box2d.py` | Fly the rocket yourself with the keyboard. |
| `compare_stages.py` | Play several training checkpoints back-to-back to see how behavior evolved. |
| `dashboard.py` | Shared sidebar-rendering code used by `play_box2d.py` / `compare_stages.py`. |

## Results

Training is CPU-only and fast: ~3,000–4,000 env steps/sec (16 parallel envs,
single-threaded PyTorch — measured faster than multi-threaded or
multiprocess `SubprocVecEnv` for this workload), so 1M steps takes roughly
5–7 minutes and 10M takes under an hour.

The current model (`models/ppo_box2d/`) was trained ~15M steps total across
several stages (full curriculum training, then fine-tuned with fixed
gravity/no wind, then again with the quadratic landing/time penalties) and
lands reliably and close to the pad center under its trained conditions.
Eval reward plateaued around 300–380 after the curriculum + fine-tuning
stages — further training at the same settings stopped improving it.

## Requirements

Python 3.11+, see `requirements.txt` (Gymnasium's Box2D extras,
stable-baselines3, PyTorch, pygame). CPU-only PyTorch is sufficient — this
network is small (default SB3 MLP) and the bottleneck is environment
stepping, not GPU compute.
