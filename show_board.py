"""Print a game as text. Usage: python show_board.py [seed] [moves]

Moves are letters: L = turn left, S = go straight, R = turn right.
Example: python show_board.py 1 LSR
"""

import sys

import numpy as np

from snake_ai.config import SimConfig
from snake_ai.snake_env import SnakeAgent

ACTIONS = {"L": 0, "S": 1, "R": 2}
RAY_NAMES = ["back-left", "left", "front-left", "ahead", "front-right", "right", "back-right"]


def show(agent: SnakeAgent) -> None:
    grid_size = agent.config.board.grid_size
    for y in range(grid_size):
        row = ""
        for x in range(grid_size):
            if (x, y) == agent.segments[0]:
                row += "H "  # head
            elif (x, y) in agent.segments:
                row += "o "  # body
            elif (x, y) == agent.apple:
                row += "A "  # apple
            else:
                row += ". "
        print(row)
    print("snake:", agent.segments)
    print("apple:", agent.apple, " eaten:", agent.apples_eaten, " alive:", agent.alive)
    print("fitness:", round(agent.fitness, 2))


def show_senses(agent: SnakeAgent) -> None:
    numbers = agent.sense()
    print("\nwhat the snake senses:")
    print("  direction     steps  closeness  apple")
    for i, name in enumerate(RAY_NAMES):
        steps = agent.last_rays[i].obstacle_dist
        print(f"  {name:<12} {steps:>6} {numbers[i]:>10.2f} {numbers[7 + i]:>6.0f}")
    print(f"  apple ahead: {numbers[14]:.2f}   apple to the right: {numbers[15]:.2f}")


seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
moves = sys.argv[2].upper() if len(sys.argv) > 2 else ""

agent = SnakeAgent(SimConfig(), np.random.default_rng(seed))
show(agent)
for move in moves:
    agent.step(ACTIONS[move])
    print(f"\nmove: {move}")
    show(agent)
show_senses(agent)
