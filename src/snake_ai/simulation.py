"""The training loop: play, score, evolve, repeat."""

from __future__ import annotations

import numpy as np

from snake_ai.config import SimConfig
from snake_ai.evolution import GeneticAlgorithm
from snake_ai.neural_net import NeuralNetwork
from snake_ai.snake_env import SnakeAgent


class SnakeSimulation:
    """One snake you can watch, plus the rest of its generation in the background."""

    def __init__(self, config: SimConfig, seed: int | None = None) -> None:
        self.config = config
        self._rng = np.random.default_rng(seed)
        self.ga = GeneticAlgorithm(config.evolution, seed)
        self.brains = self.ga.create_initial_population()
        self.active_brain = self.brains[0]  # the brain of the snake you watch
        self.agent = SnakeAgent(config, self._new_rng())

        self.all_time_best_apples = 0
        self.all_time_best_length = len(self.agent.segments)
        self.all_time_best_fitness = 0.0
        self._waited = 0.0  # seconds that have passed but haven't been used for a move yet

    def _new_rng(self) -> np.random.Generator:
        """Give each game its own source of random apples."""
        return np.random.default_rng(int(self._rng.integers(0, 2**31 - 1)))

    def _play_one_move(self, agent: SnakeAgent, brain: NeuralNetwork) -> None:
        """See, think, act."""
        scores, _ = brain.forward(agent.sense())
        agent.step(int(np.argmax(scores)))

    def _play_whole_game(self, brain: NeuralNetwork) -> SnakeAgent:
        """Play one game at full speed without showing it, and return the finished snake."""
        agent = SnakeAgent(self.config, self._new_rng())
        while agent.alive:
            self._play_one_move(agent, brain)
        return agent

    def _update_records(self, agent: SnakeAgent) -> None:
        self.all_time_best_apples = max(self.all_time_best_apples, agent.apples_eaten)
        self.all_time_best_length = max(self.all_time_best_length, len(agent.segments))
        self.all_time_best_fitness = max(self.all_time_best_fitness, agent.fitness)

    def step_tick(self) -> bool:
        """Move the visible snake once. Returns True if it died and a new generation began."""
        self._play_one_move(self.agent, self.active_brain)
        self._update_records(self.agent)
        if self.agent.alive:
            return False
        self._evolve_next_generation()
        return True

    def _evolve_next_generation(self) -> None:
        """Let the other snakes play too, breed the next generation, and start again."""
        agents = [self.agent]  # the visible snake has already played
        for brain in self.brains[1:]:
            agent = self._play_whole_game(brain)
            self._update_records(agent)
            agents.append(agent)

        self.brains = self.ga.evolve(
            self.brains,
            [agent.fitness for agent in agents],
            [agent.apples_eaten for agent in agents],
            [len(agent.segments) for agent in agents],
        )
        self.active_brain = self.brains[0]  # evolve() puts the best snake first
        self.agent.reset()
        self._waited = 0.0

    def update(self, dt: float, sim_speed: int = 1) -> None:
        """Let dt seconds pass. The window calls this for every frame it draws."""
        if dt <= 0.0:
            return
        seconds_per_move = 1.0 / self.config.steps_per_second
        self._waited += dt * max(1, sim_speed)
        while self._waited >= seconds_per_move:
            self._waited -= seconds_per_move
            if self.step_tick():
                break  # a new generation started, so show it from the beginning
