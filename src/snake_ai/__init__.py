"""A snake game whose players learn by evolution."""

from snake_ai.config import BoardConfig, EvolutionConfig, SimConfig
from snake_ai.evolution import GenerationStats, GeneticAlgorithm
from snake_ai.neural_net import NeuralNetwork
from snake_ai.simulation import SnakeSimulation

__all__ = [
    "BoardConfig",
    "EvolutionConfig",
    "GenerationStats",
    "GeneticAlgorithm",
    "NeuralNetwork",
    "SimConfig",
    "SnakeSimulation",
]
