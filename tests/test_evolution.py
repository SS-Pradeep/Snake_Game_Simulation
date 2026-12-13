# SPDX-License-Identifier: MIT
# Copyright (c) 2026 watchailearn / snake-ai-reels. All rights reserved.

"""Unit tests for ``snake_ai.evolution``."""

from __future__ import annotations

import numpy as np
import pytest

from snake_ai.config import EvolutionConfig
from snake_ai.evolution import GeneticAlgorithm


def test_initial_population_and_elitism() -> None:
    """Verify initial population sizing, elitism retention, and generation increment."""
    cfg = EvolutionConfig(population_size=16, layer_sizes=(16, 8, 3), elite_count=3)
    ga = GeneticAlgorithm(cfg, seed=99)
    pop = ga.create_initial_population()
    assert len(pop) == 16
    assert ga.generation == 1

    fitness = [float(i * 10) for i in range(16)]
    apples = [i // 3 for i in range(16)]
    lengths = [3 + (i // 3) for i in range(16)]

    champ_w0 = pop[15].weights[0].copy()
    next_pop = ga.evolve(pop, fitness, apples, lengths)

    assert len(next_pop) == 16
    assert ga.generation == 2
    assert len(ga.history) == 1
    assert ga.history[0].best_fitness == 150.0
    assert ga.history[0].best_apples == 5
    assert ga.history[0].best_length == 8
    assert np.array_equal(next_pop[0].weights[0], champ_w0)


def test_evolve_rejects_mismatched_lengths() -> None:
    """Verify mismatched population metrics raise ``ValueError``."""
    cfg = EvolutionConfig(population_size=8, layer_sizes=(16, 8, 3))
    ga = GeneticAlgorithm(cfg, seed=5)
    pop = ga.create_initial_population()

    with pytest.raises(ValueError):
        ga.evolve(pop, [1.0] * 7, [0] * 8, [3] * 8)
