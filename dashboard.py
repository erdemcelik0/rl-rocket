"""Shared sidebar dashboard rendering for play_box2d.py and compare_stages.py."""

import pygame

# Import the viewport size from box2d_env (not straight from the gymnasium
# library) so we always see the patched, widened window size regardless of
# module import order.
from box2d_env import VIEWPORT_W, VIEWPORT_H

SIDEBAR_W = 300
FONT_SIZE = 18
BG = (15, 15, 25)
FG = (230, 230, 230)
DIM = (140, 140, 150)
ACCENT = (255, 210, 80)
BAR_BG = (40, 40, 55)
MAIN_COLOR = (255, 140, 60)
SIDE_COLOR = (90, 170, 255)
FUEL_COLOR = (90, 220, 120)

WINDOW_W = VIEWPORT_W + SIDEBAR_W
WINDOW_H = VIEWPORT_H


def make_window(caption="rl-rocket (box2d)"):
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption(caption)
    font = pygame.font.SysFont("consolas", FONT_SIZE)
    font_bold = pygame.font.SysFont("consolas", FONT_SIZE, bold=True)
    return screen, font, font_bold


def draw_bar(surf, x, y, w, h, frac, color, bidirectional=False):
    pygame.draw.rect(surf, BAR_BG, (x, y, w, h))
    if bidirectional:
        mid = x + w // 2
        half_w = int((w // 2) * min(abs(frac), 1.0))
        if frac >= 0:
            pygame.draw.rect(surf, color, (mid, y, half_w, h))
        else:
            pygame.draw.rect(surf, color, (mid - half_w, y, half_w, h))
        pygame.draw.line(surf, DIM, (mid, y), (mid, y + h), 1)
    else:
        fill_w = int(w * min(max(frac, 0.0), 1.0))
        pygame.draw.rect(surf, color, (x, y, fill_w, h))
    pygame.draw.rect(surf, DIM, (x, y, w, h), 1)


def draw_sidebar(
    screen,
    font,
    font_bold,
    env,
    trained_steps,
    ep,
    total_episodes,
    step_count,
    total_reward,
    stage_label=None,
):
    sidebar_rect = pygame.Rect(VIEWPORT_W, 0, SIDEBAR_W, VIEWPORT_H)
    screen.fill(BG, sidebar_rect)
    px = VIEWPORT_W + 16
    py = 12
    lh = 22

    def line(text, color=FG, bold=False):
        nonlocal py
        f = font_bold if bold else font
        screen.blit(f.render(text, True, color), (px, py))
        py += lh

    if stage_label is not None:
        line(stage_label, ACCENT, bold=True)
        py += 4

    line("MODEL", DIM, bold=True)
    if trained_steps is not None:
        line(f"trained steps: {trained_steps:,}")
    line(f"episode: {ep}/{total_episodes}")
    line(f"step: {step_count}")
    line(f"reward: {total_reward:+.1f}")
    py += 8

    line("ACTION", DIM, bold=True)
    line(f"main thrust: {env.last_main_power * 100:4.0f}%")
    draw_bar(screen, px, py, SIDEBAR_W - 32, 14, env.last_main_power, MAIN_COLOR)
    py += 24
    side_signed = env.last_side_power * env.last_side_direction
    line(f"side thrust: {side_signed * 100:+4.0f}%")
    draw_bar(screen, px, py, SIDEBAR_W - 32, 14, side_signed, SIDE_COLOR, bidirectional=True)
    py += 24
    line(f"fuel: {env.fuel_remaining * 100:4.0f}%")
    draw_bar(screen, px, py, SIDEBAR_W - 32, 14, env.fuel_remaining, FUEL_COLOR)
    py += 24 + 8

    line("ENVIRONMENT", DIM, bold=True)
    line(f"gravity: {env.gravity:6.2f} m/s^2")
    wind = env.last_wind_mag
    line(f"wind: {wind:+6.2f}")
    draw_bar(screen, px, py, SIDEBAR_W - 32, 14, wind / max(env.wind_power, 1e-6), SIDE_COLOR, bidirectional=True)
    py += 24
    line(f"terrain gap: {env.last_terrain_gap:5.2f} m")

    pygame.display.update(sidebar_rect)
