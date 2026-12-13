"""The snake game itself: one snake on one board, with no AI and no graphics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from snake_ai.config import SimConfig
from snake_ai.neural_net import FloatArray

# (x change, y change) for each direction, going clockwise.
# 0 = right, 1 = down, 2 = left, 3 = up. y grows downwards, like on a screen.
DIRECTION_VECTORS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
)


@dataclass(frozen=True)
class RayHit:
    """What the snake found when looking in one direction."""

    dx: int
    dy: int
    obstacle_dist: int  # steps until a wall or its own body
    apple_seen: bool  # is the apple in this direction, before the obstacle?


class SnakeAgent:
    """One snake playing one game."""

    def __init__(self, config: SimConfig, rng: np.random.Generator) -> None:
        self.config = config
        self._rng = rng
        self.reset()

    def reset(self) -> None:
        """Start a new game with the snake in the middle, facing right."""
        center = self.config.board.grid_size // 2
        # Never longer than the space to the left of the center, so the tail fits.
        length = min(self.config.initial_length, center + 1)

        self.direction = 0
        self.segments = [(center - i, center) for i in range(length)]  # head is first
        self.alive = True
        self.apples_eaten = 0
        self.steps_survived = 0
        self.steps_since_apple = 0
        self.hunger_limit = self.config.base_hunger_steps
        self._apple_shaping = 0.0  # small points for moving towards the apple
        self.last_rays: list[RayHit] = []  # kept so the window can draw them
        self._spawn_apple()

    def _spawn_apple(self) -> bool:
        """Put the apple on a random empty cell. Returns False if the board is full."""
        grid_size = self.config.board.grid_size
        occupied = set(self.segments)
        free_cells = [
            (x, y)
            for y in range(grid_size)
            for x in range(grid_size)
            if (x, y) not in occupied
        ]
        if not free_cells:
            return False
        choice = int(self._rng.integers(0, len(free_cells)))
        self.apple = free_cells[choice]
        return True

    def _ray_directions(self) -> list[tuple[int, int]]:
        """The 7 directions the snake looks in, from its own point of view."""
        fx, fy = DIRECTION_VECTORS[self.direction]  # forward
        rx, ry = -fy, fx  # the snake's right-hand side
        return [
            (-fx - rx, -fy - ry),  # 0: back-left
            (-rx, -ry),  # 1: left
            (fx - rx, fy - ry),  # 2: front-left
            (fx, fy),  # 3: ahead
            (fx + rx, fy + ry),  # 4: front-right
            (rx, ry),  # 5: right
            (-fx + rx, -fy + ry),  # 6: back-right
        ]

    def _look(self, dx: int, dy: int, body: set[tuple[int, int]]) -> RayHit:
        """Walk from the head in one direction until something blocks the way."""
        grid_size = self.config.board.grid_size
        x, y = self.segments[0]
        distance = 0
        apple_seen = False
        while True:
            x += dx
            y += dy
            distance += 1
            if x < 0 or x >= grid_size or y < 0 or y >= grid_size:
                break  # wall
            if (x, y) == self.apple:
                apple_seen = True  # an apple doesn't block the view, so keep going
            if (x, y) in body:
                break  # its own body
        return RayHit(dx, dy, distance, apple_seen)

    def sense(self) -> FloatArray:
        """Describe the board as 16 numbers, the input for the neural network.

        0-6:   how close the nearest obstacle is in each of the 7 directions (1 = touching)
        7-13:  1 if the apple is visible in that direction, otherwise 0
        14:    is the apple ahead (+1) or behind (-1)?
        15:    is the apple to the right (+1) or to the left (-1)?
        """
        # 1. Look in all 7 directions.
        body = set(self.segments[1:])
        rays = [self._look(dx, dy, body) for dx, dy in self._ray_directions()]
        self.last_rays = rays
        closeness = [1.0 / ray.obstacle_dist for ray in rays]
        apple_seen = [1.0 if ray.apple_seen else 0.0 for ray in rays]

        # 2. Make an arrow of length 1 that points from the head to the apple.
        to_x = float(self.apple[0] - self.segments[0][0])
        to_y = float(self.apple[1] - self.segments[0][1])
        length = float(np.hypot(to_x, to_y))
        if length > 0:
            to_x, to_y = to_x / length, to_y / length

        # 3. How much of that arrow points ahead, and how much to the right?
        fx, fy = DIRECTION_VECTORS[self.direction]
        rx, ry = -fy, fx
        ahead = to_x * fx + to_y * fy
        right = to_x * rx + to_y * ry

        return np.array(closeness + apple_seen + [ahead, right], dtype=np.float32)

    def step(self, action: int) -> None:
        """Play one move. action: 0 = turn left, 1 = go straight, 2 = turn right."""
        if not self.alive:
            return

        # 1. Turn.
        if action == 0:
            self.direction = (self.direction - 1) % 4
        elif action == 2:
            self.direction = (self.direction + 1) % 4

        # 2. Find the cell the head moves into.
        head_x, head_y = self.segments[0]
        dx, dy = DIRECTION_VECTORS[self.direction]
        new_x, new_y = head_x + dx, head_y + dy
        new_head = (new_x, new_y)

        # 3. Did it hit a wall?
        grid_size = self.config.board.grid_size
        if new_x < 0 or new_x >= grid_size or new_y < 0 or new_y >= grid_size:
            self.alive = False
            return

        # 4. Did it hit itself? The tail moves away this turn, unless the snake is eating.
        eating = new_head == self.apple
        body = self.segments if eating else self.segments[:-1]
        if new_head in body:
            self.alive = False
            return

        # 5. Move: add the new head, and drop the tail unless the snake just ate.
        self.segments.insert(0, new_head)
        self.steps_survived += 1

        if eating:
            self.apples_eaten += 1
            self.steps_since_apple = 0
            self._apple_shaping = 0.0  # new apple, so start the chase again
            self.hunger_limit = min(
                self.config.max_hunger_steps,
                self.config.base_hunger_steps + self.apples_eaten * self.config.hunger_per_apple,
            )
            if not self._spawn_apple():
                self.alive = False  # the board is full, so the game is over
        else:
            self.segments.pop()
            self.steps_since_apple += 1

            # Closer to the apple: +1. Further away: -1.2. Always kept between -12 and 12.
            apple_x, apple_y = self.apple
            old_distance = abs(head_x - apple_x) + abs(head_y - apple_y)
            new_distance = abs(new_x - apple_x) + abs(new_y - apple_y)
            change = 1.0 if new_distance < old_distance else -1.2
            self._apple_shaping = max(-12.0, min(12.0, self._apple_shaping + change))

            if self.steps_since_apple >= self.hunger_limit:
                self.alive = False  # starved

    @property
    def fitness(self) -> float:
        """Score for this game. Apples matter most, and it is never below 0."""
        score = self.apples_eaten * 150.0 + self.steps_survived * 0.20 + self._apple_shaping
        return max(0.0, score)
