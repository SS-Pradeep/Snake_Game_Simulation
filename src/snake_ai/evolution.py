"""Evolution: turn one generation of brains into the next one."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from snake_ai.config import EvolutionConfig
from snake_ai.neural_net import NeuralNetwork


@dataclass(frozen=True)
class GenerationStats:
    """The results of one finished generation."""

    generation: int
    best_fitness: float
    avg_fitness: float
    best_apples: int
    best_length: int


class GeneticAlgorithm:
    """Creates the first generation, then breeds each next one from the best snakes."""

    def __init__(self, config: EvolutionConfig, seed: int | None = None) -> None:
        self.config = config
        self._rng = np.random.default_rng(seed)
        self.generation = 1
        self.history: list[GenerationStats] = []

    def create_initial_population(self) -> list[NeuralNetwork]:
        """Make the first generation: every brain is random."""
        return [
            NeuralNetwork(self.config.layer_sizes, self._rng)
            for _ in range(self.config.population_size)
        ]

    def _pick_parent(self, brains: list[NeuralNetwork], scores: list[float]) -> NeuralNetwork:
        """Hold a tournament: pick a few random snakes and return the best of them."""
        size = min(self.config.tournament_size, len(brains))
        entrants = self._rng.choice(len(brains), size=size, replace=False)
        winner = max(entrants, key=lambda i: scores[i])
        return brains[winner]

    def evolve(
        self,
        brains: list[NeuralNetwork],
        fitness_scores: list[float],
        apples: list[int],
        lengths: list[int],
    ) -> list[NeuralNetwork]:
        """Use the results of one generation to create the next one.

        Position i in every list belongs to the same snake.
        """
        if not brains or not len(brains) == len(fitness_scores) == len(apples) == len(lengths):
            raise ValueError("All four lists must have the same length, and not be empty.")
        cfg = self.config

        # 1. Rank the snakes, best first.
        order = sorted(range(len(brains)), key=lambda i: fitness_scores[i], reverse=True)
        ranked = [brains[i] for i in order]
        scores = [float(fitness_scores[i]) for i in order]

        # 2. Write down how this generation did.
        self.history.append(
            GenerationStats(
                generation=self.generation,
                best_fitness=scores[0],
                avg_fitness=sum(scores) / len(scores),
                best_apples=int(max(apples)),
                best_length=int(max(lengths)),
            )
        )

        # 3. Elitism: the best few go through unchanged.
        elite_count = min(cfg.elite_count, cfg.population_size)
        next_brains = [brain.clone() for brain in ranked[:elite_count]]

        # 4. One more copy of the best snake, with only gentle changes.
        if len(next_brains) < cfg.population_size:
            champion = ranked[0].clone()
            champion.mutate(cfg.mutation_rate * 0.6, cfg.mutation_std * 0.5, self._rng)
            next_brains.append(champion)

        # 5. Fill the remaining places with children.
        while len(next_brains) < cfg.population_size:
            parent_a = self._pick_parent(ranked, scores)
            if self._rng.random() < cfg.crossover_rate:
                parent_b = self._pick_parent(ranked, scores)
                child = NeuralNetwork.crossover(parent_a, parent_b, self._rng)
            else:
                child = parent_a.clone()
            child.mutate(cfg.mutation_rate, cfg.mutation_std, self._rng)
            next_brains.append(child)

        self.generation += 1
        return next_brains
