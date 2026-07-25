"""Rocket landing environment built on gymnasium's Box2D LunarLanderContinuous.

Uses the ready-made Box2D physics engine instead of a custom physics model.
On top of the stock env this adds:
  - a randomized starting position/velocity/angle
  - built-in wind/turbulence, turned on
  - randomized gravity per episode
  - a depleting fuel resource that scales with thrust and is penalized
  - landing-precision reward shaping (stock env rewards ANY soft touchdown
    the same, regardless of how far from the pad it happened)
  - full 0-100% continuous throttle on the main engine (stock LunarLander
    can only run the main engine at 50-100%; it can't do less)
  - wind force, gravity, and vertical distance to the terrain directly
    below the rocket, all added to the observation
  - a per-step time penalty + episode step cap, to discourage slow/hovering
    behavior
"""

import math

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# The play area size is a plain module-level constant inside gymnasium's
# lunar_lander module, read directly (not via self.*) by the terrain/world
# building code we still inherit (reset()) and by the stock render(). We
# patch it in-place *before* importing the names below, so every piece of
# inherited code -- ours and the library's -- agrees on the bigger window.
import gymnasium.envs.box2d.lunar_lander as _ll

_ll.VIEWPORT_W = 900
_ll.VIEWPORT_H = 700

from gymnasium.envs.box2d.lunar_lander import (
    LunarLander,
    VIEWPORT_W,
    VIEWPORT_H,
    SCALE,
    FPS,
    LEG_AWAY,
    LEG_DOWN,
    MAIN_ENGINE_POWER,
    MAIN_ENGINE_Y_LOCATION,
    SIDE_ENGINE_POWER,
    SIDE_ENGINE_AWAY,
    SIDE_ENGINE_HEIGHT,
)

# Main engine at full throttle produces roughly 17-18 m/s^2 of acceleration
# (measured empirically against this Box2D model). Gravity is randomized each
# episode within this band -- always weaker than max thrust, so landing stays
# physically possible even at the strong end (-13).
DEFAULT_GRAVITY_RANGE = (-13.0, -1.0)

# Hard safety cap: if the rocket climbs this far above the visible play area,
# end the episode as a failure instead of letting it fly off-screen forever.
MAX_ALTITUDE_FACTOR = 1.4

# Fuel is a depleting resource in [0, 1]. These rates roughly drain a full
# tank in ~15s of continuous full main thrust, or ~40s of continuous side
# thrust. Once empty, engines stop producing force until the episode ends.
# Consumption is proportional to thrust force: main_power/side_power are the
# same 0..1 throttle fractions used to scale the physical engine force, so
# firing harder always burns fuel faster.
MAIN_FUEL_RATE = 0.0015
SIDE_FUEL_RATE = 0.0006

MAX_EPISODE_STEPS = 1000

# End-of-episode-only reward. There is no per-step signal at all:
#   - crashed (hard contact, out of bounds sideways, or blew past the
#     altitude cap) -> flat CRASH_PENALTY, nothing else counted.
#   - landed (anywhere) -> a distance-to-pad bonus only (no more flat
#     achievement bonus -- the model reliably lands now, so precision should
#     be the only thing driving the landing reward). The falloff is
#     quadratic in offset, not linear: LANDING_DIST_BONUS_MAX at dead
#     center, dropping increasingly fast as offset grows, down to
#     LANDING_DIST_BONUS_MIN at the edge of the playable width -- mild
#     penalty for being slightly off, steep penalty for being sloppy.
#   - truncated while still airborne (ran out of time without landing or
#     crashing) -> rewarded only by how close to the terrain directly below
#     it ended up (TERRAIN_GAP_PENALTY_SCALE), same as the landed case.
#   - in every case that didn't crash, a fuel/time penalty is then
#     subtracted based on total fuel spent and step budget used.
CRASH_PENALTY = -200.0
LANDING_DIST_BONUS_MAX = 100.0
LANDING_DIST_BONUS_MIN = -100.0
TERRAIN_GAP_PENALTY_SCALE = 50.0  # normalized vertical gap to terrain, capped at 1.0
FUEL_PENALTY_SCALE = 50.0    # total fuel used is in [0, 1]
TIME_PENALTY_SCALE = 50.0    # scales (step_count / MAX_EPISODE_STEPS)^2 -- cheap early, steep near the cap

# Dense, every-step shaping on top of the terminal reward above. With
# 800-1000+ step episodes and reward paid only at the end, PPO can't tell
# "nearly landed" from "flailed randomly" -- both end in roughly the same
# crash penalty, so gradients carry almost no signal. This restores the
# classic potential-based LunarLander shaping (reward the *change* each step
# in distance/velocity/angle-to-pad, plus leg contact), which gives a smooth
# signal throughout descent instead of only at the end.
SHAPING_DIST_SCALE = 100.0
SHAPING_VEL_SCALE = 100.0
SHAPING_ANGLE_SCALE = 100.0
SHAPING_LEG_CONTACT_BONUS = 10.0

# Curriculum defaults: how wide the spawn-angle and gravity randomization
# start out. train_box2d.py's CurriculumCallback widens both toward the
# DEFAULT_* ranges above as training progresses, instead of handing a
# from-scratch policy the hardest settings immediately.
EASY_ANGLE_MAX = math.pi / 12       # ~15 degrees
EASY_GRAVITY_RANGE = (-11.0, -9.0)  # close to Earth gravity, narrow band

# Time-penalty curriculum: kept low while the agent is still learning to
# land at all, then ramped up toward TIME_PENALTY_SCALE later in training
# (see CurriculumCallback) to push a model that already lands reliably
# toward doing it faster, without teaching rushed/reckless crashes early on.
EASY_TIME_PENALTY_SCALE = 10.0


class RocketLanderBox2D(LunarLander):
    def __init__(
        self,
        render_mode=None,
        wind_power=10.0,
        turbulence_power=1.5,
        gravity_range=DEFAULT_GRAVITY_RANGE,
        angle_max=math.pi / 2,
        time_penalty_scale=TIME_PENALTY_SCALE,
    ):
        super().__init__(
            render_mode=render_mode,
            continuous=True,
            gravity=sum(gravity_range) / 2,
            enable_wind=True,
            wind_power=wind_power,
            turbulence_power=turbulence_power,
        )
        self.angle_max = angle_max
        self.time_penalty_scale = time_penalty_scale
        self._set_gravity_range(gravity_range)
        self.max_altitude = (VIEWPORT_H / SCALE) * MAX_ALTITUDE_FACTOR

        # Extend the inherited 8-dim observation with: fuel, wind, gravity,
        # and vertical distance to the terrain below.
        low = np.append(self.observation_space.low, [0.0, -1.0, -1.0, -2.5]).astype(np.float32)
        high = np.append(self.observation_space.high, [1.0, 1.0, 1.0, 2.5]).astype(np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        self.fuel_remaining = 1.0
        self.last_main_power = 0.0
        self.last_side_power = 0.0
        self.last_side_direction = 0.0
        self.last_wind_mag = 0.0
        self.last_terrain_gap = 0.0
        self.step_count = 0

    def _set_gravity_range(self, gravity_range):
        self.gravity_range = gravity_range
        self._gravity_mid = sum(gravity_range) / 2
        # Guard against a fixed (zero-width) gravity range: the numerator
        # (self.gravity - mid) is always exactly 0 in that case anyway, so
        # any nonzero denominator keeps gravity_norm at a safe 0 instead of NaN.
        self._gravity_half_range = max((gravity_range[1] - gravity_range[0]) / 2, 1e-6)

    def set_difficulty(self, angle_max=None, gravity_range=None, time_penalty_scale=None):
        """Called by the training curriculum to widen randomization ranges
        (and ramp the time penalty) mid-training. Takes effect immediately
        for time_penalty_scale, and from the next reset() onward for the
        randomization ranges."""
        if angle_max is not None:
            self.angle_max = angle_max
        if gravity_range is not None:
            self._set_gravity_range(gravity_range)
        if time_penalty_scale is not None:
            self.time_penalty_scale = time_penalty_scale

    def _terrain_height_at(self, x):
        for p1, p2, _, _ in self.sky_polys:
            x1, x2 = p1[0], p2[0]
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            if lo <= x <= hi:
                if x2 == x1:
                    return p1[1]
                t = (x - x1) / (x2 - x1)
                return p1[1] + t * (p2[1] - p1[1])
        return self.sky_polys[0][0][1] if x < self.sky_polys[0][0][0] else self.sky_polys[-1][1][1]

    def reset(self, *, seed=None, options=None):
        # Seed np_random first so we can sample gravity before the Box2D
        # world is (re)built inside LunarLander.reset(), which reads
        # self.gravity at that point.
        gym.Env.reset(self, seed=seed)
        self.gravity = float(self.np_random.uniform(*self.gravity_range))

        obs, info = super().reset(seed=None, options=options)
        rng = self.np_random

        W = VIEWPORT_W / SCALE
        H = VIEWPORT_H / SCALE

        x = rng.uniform(W * 0.15, W * 0.85)
        y = rng.uniform(H * 0.65, H * 0.95)
        vx = rng.uniform(-2.0, 2.0)
        vy = rng.uniform(-2.0, 0.0)
        angle = rng.uniform(-self.angle_max, self.angle_max)

        self.lander.position = (x, y)
        self.lander.linearVelocity = (vx, vy)
        self.lander.angle = angle
        self.lander.angularVelocity = 0.0

        # Legs are separate dynamic bodies joined to the lander; they were
        # created next to the original spawn point, so they must be moved
        # (and re-rotated) along with the lander or the joint solver will
        # yank them into a violent spin on the next physics step.
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        for leg, i in zip(self.legs, (-1, +1)):
            offset_x, offset_y = -i * LEG_AWAY / SCALE, 0.0
            world_dx = offset_x * cos_a - offset_y * sin_a
            world_dy = offset_x * sin_a + offset_y * cos_a
            leg.position = (x + world_dx, y + world_dy)
            leg.angle = angle + i * 0.05
            leg.linearVelocity = (vx, vy)
            leg.angularVelocity = 0.0

        self.fuel_remaining = 1.0
        self.last_main_power = 0.0
        self.last_side_power = 0.0
        self.last_side_direction = 0.0
        self.last_wind_mag = 0.0
        self.last_terrain_gap = 0.0
        self.step_count = 0

        obs, _, _, _, info = self.step(np.array([-1.0, 0.0], dtype=np.float32))
        return obs, info

    def step(self, action):
        assert self.lander is not None
        action = np.clip(action, -1.0, 1.0).astype(np.float64)
        self.step_count += 1

        # --- wind / turbulence (same model as stock LunarLander) ---
        wind_mag = 0.0
        if self.enable_wind and not (self.legs[0].ground_contact or self.legs[1].ground_contact):
            wind_mag = (
                math.tanh(math.sin(0.02 * self.wind_idx) + math.sin(math.pi * 0.01 * self.wind_idx))
                * self.wind_power
            )
            self.wind_idx += 1
            self.lander.ApplyForceToCenter((wind_mag, 0.0), True)

            torque_mag = (
                math.tanh(math.sin(0.02 * self.torque_idx) + math.sin(math.pi * 0.01 * self.torque_idx))
                * self.turbulence_power
            )
            self.torque_idx += 1
            self.lander.ApplyTorque(torque_mag, True)
        self.last_wind_mag = wind_mag

        tip = (math.sin(self.lander.angle), math.cos(self.lander.angle))
        side = (-tip[1], tip[0])
        dispersion = [self.np_random.uniform(-1.0, 1.0) / SCALE for _ in range(2)]

        # --- main engine: full continuous 0..100% throttle ---
        # Stock LunarLander maps action[0]<=0 to "off" and action[0]>0 to a
        # floored 50..100% range (the engine can't run below half power).
        # We remap the same [-1, 1] input linearly across the whole 0..100%
        # range instead, so the agent can command any throttle level.
        m_power = float(np.clip((action[0] + 1.0) * 0.5, 0.0, 1.0))
        if self.fuel_remaining <= 0.0:
            m_power = 0.0

        if m_power > 0.0:
            ox = tip[0] * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0]) + side[0] * dispersion[1]
            oy = -tip[1] * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0]) - side[1] * dispersion[1]
            impulse_pos = (self.lander.position[0] + ox, self.lander.position[1] + oy)
            if self.render_mode is not None:
                p = self._create_particle(3.5, impulse_pos[0], impulse_pos[1], m_power)
                p.ApplyLinearImpulse(
                    (ox * MAIN_ENGINE_POWER * m_power, oy * MAIN_ENGINE_POWER * m_power),
                    impulse_pos,
                    True,
                )
            self.lander.ApplyLinearImpulse(
                (-ox * MAIN_ENGINE_POWER * m_power, -oy * MAIN_ENGINE_POWER * m_power),
                impulse_pos,
                True,
            )

        # --- side/orientation engines: full continuous 0..100% throttle ---
        # Same fix as the main engine: stock LunarLander only fires these
        # above a |action[1]| > 0.5 deadzone and then floors power at 50%.
        # We drop the deadzone and floor so any commanded strength works.
        s_power = 0.0
        direction = 0.0
        if self.fuel_remaining > 0.0:
            direction = float(np.sign(action[1]))
            s_power = float(np.clip(np.abs(action[1]), 0.0, 1.0))

        if s_power > 0.0:
            ox = tip[0] * dispersion[0] + side[0] * (3 * dispersion[1] + direction * SIDE_ENGINE_AWAY / SCALE)
            oy = -tip[1] * dispersion[0] - side[1] * (3 * dispersion[1] + direction * SIDE_ENGINE_AWAY / SCALE)
            impulse_pos = (
                self.lander.position[0] + ox - tip[0] * 17 / SCALE,
                self.lander.position[1] + oy + tip[1] * SIDE_ENGINE_HEIGHT / SCALE,
            )
            if self.render_mode is not None:
                p = self._create_particle(0.7, impulse_pos[0], impulse_pos[1], s_power)
                p.ApplyLinearImpulse(
                    (ox * SIDE_ENGINE_POWER * s_power, oy * SIDE_ENGINE_POWER * s_power),
                    impulse_pos,
                    True,
                )
            self.lander.ApplyLinearImpulse(
                (-ox * SIDE_ENGINE_POWER * s_power, -oy * SIDE_ENGINE_POWER * s_power),
                impulse_pos,
                True,
            )

        fuel_used = m_power * MAIN_FUEL_RATE + s_power * SIDE_FUEL_RATE
        self.fuel_remaining = max(0.0, self.fuel_remaining - fuel_used)
        self.last_main_power = m_power
        self.last_side_power = s_power
        self.last_side_direction = direction

        self.world.Step(1.0 / FPS, 6 * 30, 2 * 30)

        pos = self.lander.position
        vel = self.lander.linearVelocity
        terrain_y = self._terrain_height_at(pos.x)
        self.last_terrain_gap = pos.y - terrain_y

        state = [
            (pos.x - VIEWPORT_W / SCALE / 2) / (VIEWPORT_W / SCALE / 2),
            (pos.y - (self.helipad_y + LEG_DOWN / SCALE)) / (VIEWPORT_H / SCALE / 2),
            vel.x * (VIEWPORT_W / SCALE / 2) / FPS,
            vel.y * (VIEWPORT_H / SCALE / 2) / FPS,
            self.lander.angle,
            20.0 * self.lander.angularVelocity / FPS,
            1.0 if self.legs[0].ground_contact else 0.0,
            1.0 if self.legs[1].ground_contact else 0.0,
        ]

        # Dense per-step shaping: reward the *change* in a potential function
        # of distance/velocity/angle-to-pad plus leg contact, each step, so
        # PPO gets a smooth gradient throughout descent instead of only at
        # the end. This is the classic potential-based LunarLander shaping.
        shaping = (
            -SHAPING_DIST_SCALE * math.sqrt(state[0] * state[0] + state[1] * state[1])
            - SHAPING_VEL_SCALE * math.sqrt(state[2] * state[2] + state[3] * state[3])
            - SHAPING_ANGLE_SCALE * abs(state[4])
            + SHAPING_LEG_CONTACT_BONUS * state[6]
            + SHAPING_LEG_CONTACT_BONUS * state[7]
        )
        shaping_reward = 0.0
        if self.prev_shaping is not None:
            shaping_reward = shaping - self.prev_shaping
        self.prev_shaping = shaping

        # On top of that dense signal, everything else is decided once, at
        # episode end:
        #   - crashed (hard contact, flew out of bounds sideways, or blew
        #     past the altitude cap) -> flat CRASH_PENALTY.
        #   - landed (anywhere) -> LANDING_FLAT_BONUS + a distance-to-pad
        #     bonus between LANDING_DIST_BONUS_MIN and LANDING_DIST_BONUS_MAX,
        #     plus the terrain-closeness bonus below.
        #   - truncated while still airborne (neither landed nor crashed) ->
        #     rewarded only by closeness to the terrain directly below it.
        #   - in every non-crash case, a fuel/time penalty is subtracted.
        terminated = False
        crashed = False
        if self.game_over or abs(state[0]) >= 1.0:
            terminated = True
            crashed = True
        if not self.lander.awake:
            terminated = True
        if not terminated and pos.y > self.max_altitude:
            terminated = True
            crashed = True

        truncated = self.step_count >= MAX_EPISODE_STEPS
        landed = (not crashed) and (not self.lander.awake)

        if terminated or truncated:
            if crashed:
                base = CRASH_PENALTY
            else:
                gap_norm = min(abs(self.last_terrain_gap) / (VIEWPORT_H / SCALE / 2), 1.0)
                terrain_bonus = TERRAIN_GAP_PENALTY_SCALE * (1.0 - gap_norm)
                if landed:
                    offset = min(abs(state[0]), 1.0)  # 0 at pad center .. 1 at the out-of-bounds edge
                    dist_bonus = LANDING_DIST_BONUS_MAX - (LANDING_DIST_BONUS_MAX - LANDING_DIST_BONUS_MIN) * offset ** 2
                    base = dist_bonus + terrain_bonus
                else:
                    base = terrain_bonus  # ran out of time still airborne

            fuel_used_total = 1.0 - self.fuel_remaining
            time_frac = self.step_count / MAX_EPISODE_STEPS
            penalty = FUEL_PENALTY_SCALE * fuel_used_total + self.time_penalty_scale * time_frac ** 2
            reward = shaping_reward + base - penalty
        else:
            reward = shaping_reward

        wind_norm = wind_mag / self.wind_power if self.wind_power else 0.0
        gravity_norm = (self.gravity - self._gravity_mid) / self._gravity_half_range
        terrain_gap_norm = self.last_terrain_gap / (VIEWPORT_H / SCALE / 2)

        obs = np.array(
            state + [self.fuel_remaining, wind_norm, gravity_norm, terrain_gap_norm],
            dtype=np.float32,
        )

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, {}
