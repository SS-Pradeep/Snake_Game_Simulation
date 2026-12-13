# SPDX-License-Identifier: MIT
# Copyright (c) 2026 watchailearn / snake-ai-reels. All rights reserved.

"""Integration tests for single-snake ``snake_ai.simulation`` lifecycle and evolution."""

from __future__ import annotations

from snake_ai.config import BoardConfig, EvolutionConfig, SimConfig
from snake_ai.simulation import SnakeSimulation


def _run_generation(sim: SnakeSimulation, max_ticks: int = 1200) -> None:
    """Step ``sim`` tick-by-tick until the visible snake dies and evolves."""
    start_gen = sim.ga.generation
    for _ in range(max_ticks):
        if sim.step_tick() or sim.ga.generation > start_gen:
            return
    raise AssertionError(f"Generation {start_gen} did not terminate within {max_ticks} ticks.")


def test_single_snake_gen1_struggles_and_evolves_over_10_generations() -> None:
    """Verify single live snake starts untrained and improves cleanly across 10 generations."""
    cfg = SimConfig(
        board=BoardConfig(grid_size=14),
        evolution=EvolutionConfig(population_size=64, layer_sizes=(16, 16, 10, 3)),
    )
    sim = SnakeSimulation(cfg, seed=42)
    assert sim.agent.alive
    assert sim.active_brain is sim.brains[0]

    _run_generation(sim)
    gen1_stats = sim.ga.history[0]
    assert gen1_stats.avg_fitness < 100.0

    for _ in range(9):
        _run_generation(sim)

    assert sim.ga.generation == 11
    assert len(sim.ga.history) == 10
    best_later_avg = max(s.avg_fitness for s in sim.ga.history[3:])
    assert best_later_avg >= gen1_stats.avg_fitness * 3.0
    assert sim.all_time_best_apples >= 12


def test_fixed_seed_determinism() -> None:
    """Verify two single-snake simulations with identical seeds match on Gen 1."""
    cfg = SimConfig(
        board=BoardConfig(grid_size=12),
        evolution=EvolutionConfig(population_size=16),
    )
    sim_a = SnakeSimulation(cfg, seed=1234)
    sim_b = SnakeSimulation(cfg, seed=1234)

    _run_generation(sim_a)
    _run_generation(sim_b)

    assert sim_a.ga.history[0] == sim_b.ga.history[0]
