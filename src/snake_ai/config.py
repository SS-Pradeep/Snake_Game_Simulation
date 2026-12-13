"""All the settings for the snake simulation, kept in one place."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BoardConfig:
    """The playing field."""

    grid_size: int = 14  # playable cells per side
    border_tiles: int = 1  # wall thickness in cells (drawing only)
    tile_size: float = 60.0  # pixels per cell (drawing only)

    @property
    def total_tiles(self) -> int:
        """Cells per side, including the wall on both sides."""
        return self.grid_size + 2 * self.border_tiles

    @property
    def board_px(self) -> float:
        """Width and height of the whole board in pixels."""
        return self.total_tiles * self.tile_size


@dataclass(frozen=True)
class EvolutionConfig:
    """How the snakes learn from one generation to the next."""

    population_size: int = 64  # snakes per generation
    layer_sizes: tuple[int, ...] = (16, 16, 10, 3)  # 16 senses in, 3 moves out
    elite_count: int = 6  # best snakes copied unchanged
    tournament_size: int = 4  # snakes compared when picking a parent
    crossover_rate: float = 0.75  # chance of mixing two parents
    mutation_rate: float = 0.14  # chance that each weight changes
    mutation_std: float = 0.30  # typical size of a change


@dataclass(frozen=True)
class SimConfig:
    """The rules of one game, plus the two configs above."""

    board: BoardConfig = field(default_factory=BoardConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    steps_per_second: float = 10.0  # speed of the snake you watch
    initial_length: int = 3  # starting size of the snake
    base_hunger_steps: int = 80  # moves allowed without eating
    hunger_per_apple: int = 6  # extra moves allowed per apple eaten
    max_hunger_steps: int = 220  # upper limit on that allowance
