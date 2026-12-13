"""Play the snake game in a window.

Arrow keys = move, Space = new game, Esc = quit.
A = let a new random brain play, V = show what the snake sees.
S = save the brain that is playing, L = load the saved brain and let it play.
"""

from pathlib import Path

import numpy as np
import pygame

from snake_ai.config import BoardConfig, SimConfig
from snake_ai.neural_net import NeuralNetwork
from snake_ai.snake_env import SnakeAgent

# Colors are (red, green, blue), each from 0 to 255.
WALL = (60, 66, 82)
FLOOR = (22, 25, 34)
HEAD = (150, 240, 130)
BODY = (70, 170, 90)
APPLE = (235, 75, 75)
TEXT = (235, 238, 245)
RAY = (120, 135, 175)
RAY_APPLE = (250, 210, 90)

BRAIN_FILE = Path(__file__).with_name("brain.npz")  # next to this file
TEXT_BAR = 50  # height in pixels of the strip under the board
FPS = 60  # how often the window is redrawn each second

# Same numbers as DIRECTION_VECTORS: 0 = right, 1 = down, 2 = left, 3 = up.
KEY_DIRECTIONS = {
    pygame.K_RIGHT: 0,
    pygame.K_DOWN: 1,
    pygame.K_LEFT: 2,
    pygame.K_UP: 3,
}


def choose_action(agent: SnakeAgent, wanted: int) -> int:
    """Change "go up" (arrow key) into "turn left" (what step() understands)."""
    turn = (wanted - agent.direction) % 4
    if turn == 1:
        return 2  # turn right
    if turn == 3:
        return 0  # turn left
    return 1  # same direction, or backwards, which isn't allowed: go straight


def draw_rays(screen: pygame.Surface, agent: SnakeAgent) -> None:
    """Draw a line from the head to the first obstacle in each of the 7 directions."""
    board = agent.config.board

    def center_of(x: int, y: int) -> tuple[float, float]:
        return (
            (board.border_tiles + x + 0.5) * board.tile_size,
            (board.border_tiles + y + 0.5) * board.tile_size,
        )

    agent.sense()
    head_x, head_y = agent.segments[0]
    for ray in agent.last_rays:
        color = RAY_APPLE if ray.apple_seen else RAY
        end_x = head_x + ray.dx * ray.obstacle_dist
        end_y = head_y + ray.dy * ray.obstacle_dist
        pygame.draw.line(screen, color, center_of(head_x, head_y), center_of(end_x, end_y), 3)
        pygame.draw.circle(screen, color, center_of(end_x, end_y), 7)


def draw(
    screen: pygame.Surface,
    font: pygame.font.Font,
    agent: SnakeAgent,
    message: str,
    show_rays: bool,
) -> None:
    """Draw the whole picture from scratch, from back to front."""
    board = agent.config.board
    tile = int(board.tile_size)
    edge = board.border_tiles * tile

    def draw_cell(cell: tuple[int, int], color: tuple[int, int, int]) -> None:
        x, y = cell
        # 2 pixels smaller than the tile, so you can see gaps between cells.
        rect = (edge + x * tile + 1, edge + y * tile + 1, tile - 2, tile - 2)
        pygame.draw.rect(screen, color, rect, border_radius=6)

    screen.fill(WALL)
    pygame.draw.rect(screen, FLOOR, (edge, edge, board.grid_size * tile, board.grid_size * tile))

    draw_cell(agent.apple, APPLE)
    for segment in agent.segments[1:]:
        draw_cell(segment, BODY)
    if show_rays:
        draw_rays(screen, agent)
    draw_cell(agent.segments[0], HEAD)

    text = f"Apples: {agent.apples_eaten}   Fitness: {agent.fitness:.1f}   {message}"
    screen.blit(font.render(text, True, TEXT), (edge, int(board.board_px)))


def main() -> None:
    # Smaller tiles and a slower snake than the defaults, to suit a person playing.
    config = SimConfig(board=BoardConfig(tile_size=40.0), steps_per_second=6.0)
    rng = np.random.default_rng()
    agent = SnakeAgent(config, rng)
    brain: NeuralNetwork | None = None  # None means you are playing
    scores = np.zeros(3)  # what the brain thinks of left, straight and right

    pygame.init()
    width = int(config.board.board_px)
    screen = pygame.display.set_mode((width, width + TEXT_BAR))
    pygame.display.set_caption("Snake")
    font = pygame.font.Font(None, 26)
    clock = pygame.time.Clock()

    turns: list[int] = []  # arrow keys pressed but not used yet
    show_rays = False
    started = False
    waited = 0.0  # seconds since the last move
    running = True

    while running:
        # 1. Read the keyboard.
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_s and brain is not None:
                    brain.save(BRAIN_FILE)
                    pygame.display.set_caption("Snake - brain saved")
                elif event.key == pygame.K_l and not BRAIN_FILE.exists():
                    pygame.display.set_caption("Snake - no saved brain yet")
                elif event.key in (pygame.K_SPACE, pygame.K_a, pygame.K_l):
                    if event.key == pygame.K_a:
                        brain = NeuralNetwork(config.evolution.layer_sizes, rng)
                        pygame.display.set_caption("Snake - new random brain")
                    elif event.key == pygame.K_l:
                        brain = NeuralNetwork.load(BRAIN_FILE, config.evolution.layer_sizes)
                        pygame.display.set_caption("Snake - saved brain")
                    else:
                        brain = None
                        pygame.display.set_caption("Snake")
                    agent.reset()
                    turns.clear()
                    waited = 0.0
                    scores = np.zeros(3)
                    started = brain is not None  # a brain starts by itself
                elif event.key == pygame.K_v:
                    show_rays = not show_rays
                elif event.key in KEY_DIRECTIONS and brain is None:
                    turns.append(KEY_DIRECTIONS[event.key])
                    started = True

        # 2. Move the snake when enough time has passed.
        if started and agent.alive and waited >= 1.0 / config.steps_per_second:
            if brain is not None:
                scores, _ = brain.forward(agent.sense())
                action = int(np.argmax(scores))  # the position of the highest score
            else:
                wanted = turns.pop(0) if turns else agent.direction
                action = choose_action(agent, wanted)
            agent.step(action)
            waited = 0.0

        # 3. Draw the picture and show it.
        if not agent.alive:
            message = "Game over! Space = you play, A = brain"
        elif not started:
            message = "Press an arrow key, or A for the brain"
        elif brain is not None:
            message = f"left {scores[0]:+.2f}  straight {scores[1]:+.2f}  right {scores[2]:+.2f}"
        else:
            message = ""
        draw(screen, font, agent, message, show_rays)
        pygame.display.flip()

        # 4. Wait for the next frame.
        seconds = clock.tick(FPS) / 1000
        if started:
            waited += seconds

    pygame.quit()


if __name__ == "__main__":
    main()
