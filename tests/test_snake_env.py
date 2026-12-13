# SPDX-License-Identifier: MIT
# Copyright (c) 2026 watchailearn / snake-ai-reels. All rights reserved.

"""Unit tests for ``snake_ai.snake_env`` grid physics, sensing, and starvation."""

from __future__ import annotations

import numpy as np

from snake_ai.config import BoardConfig, SimConfig
from snake_ai.snake_env import SnakeAgent


def test_wall_collision_kills_snake() -> None:
    """Verify hitting the outer border wall terminates the episode."""
    cfg = SimConfig(board=BoardConfig(grid_size=8), initial_length=3)
    agent = SnakeAgent(cfg, np.random.default_rng(1))
    agent.segments = [(7, 3), (6, 3), (5, 3)]
    agent.direction = 0  # Facing right toward x=8 wall
    agent.apple = (0, 0)

    agent.step(1)  # Straight into wall
    assert not agent.alive


def test_self_collision_and_tail_vacancy() -> None:
    """Verify moving onto body kills snake, except moving onto the vacating tail cell."""
    cfg = SimConfig(board=BoardConfig(grid_size=8), initial_length=4)
    agent = SnakeAgent(cfg, np.random.default_rng(2))
    # Square loop where (3,3) -> (3,4) is the current tail tip.
    agent.segments = [(3, 3), (4, 3), (4, 4), (3, 4)]
    agent.direction = 2  # Facing left; turning left (0) moves down onto (3,4)
    agent.apple = (0, 0)

    agent.step(0)  # Turn left -> down to (3,4) vacated by tail
    assert agent.alive
    assert agent.segments[0] == (3, 4)

    # Now construct a 5-segment U-shape where turning hits segment index 3 (not tail).
    agent.segments = [(3, 3), (4, 3), (4, 4), (3, 4), (2, 4)]
    agent.direction = 2
    agent.step(0)  # Down to (3,4) which stays occupied
    assert not agent.alive


def test_apple_eating_grows_snake_and_resets_hunger() -> None:
    """Verify eating an apple increments length, count, and resets starvation clock."""
    cfg = SimConfig(board=BoardConfig(grid_size=10), initial_length=3, base_hunger_steps=20)
    agent = SnakeAgent(cfg, np.random.default_rng(3))
    agent.segments = [(4, 4), (3, 4), (2, 4)]
    agent.direction = 0
    agent.apple = (5, 4)
    agent.steps_since_apple = 15

    agent.step(1)  # Straight onto apple
    assert agent.alive
    assert agent.apples_eaten == 1
    assert len(agent.segments) == 4
    assert agent.steps_since_apple == 0
    assert agent.apple not in agent.segments


def test_starvation_timeout_kills_circling_snake() -> None:
    """Verify snakes die cleanly when exceeding ``hunger_limit`` without eating."""
    cfg = SimConfig(board=BoardConfig(grid_size=14), base_hunger_steps=6)
    agent = SnakeAgent(cfg, np.random.default_rng(4))
    agent.apple = (0, 0)

    # Turn right repeatedly in a safe 2x2 loop in the middle of the board.
    for _ in range(6):
        if agent.alive:
            agent.step(2)
    assert not agent.alive


def test_egocentric_ray_sensing_detects_apple_and_bearing() -> None:
    """Verify straight-ahead ray sees apple and food bearing projects onto forward axis."""
    cfg = SimConfig(board=BoardConfig(grid_size=14))
    agent = SnakeAgent(cfg, np.random.default_rng(5))
    agent.segments = [(4, 7), (3, 7), (2, 7)]
    agent.direction = 0  # Facing right (+X)
    agent.apple = (8, 7)  # 4 cells straight ahead

    obs = agent.sense()
    assert obs.shape == (16,)
    assert obs.dtype == np.float32
    # Ray index 3 is straight ahead (0 deg); wall at x=14 is 10 steps away -> 0.1
    assert np.isclose(obs[3], 0.1)
    assert obs[10] == 1.0  # Apple seen on ray 3
    assert np.isclose(obs[14], 1.0)  # Forward projection = +1.0
    assert np.isclose(obs[15], 0.0)  # Right projection = 0.0
