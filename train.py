"""Train the snakes, and watch the best one play and think. Usage: python train.py [seed]

Space = pause, Right = make one move, Up / Down = faster / slower,
N = skip to the next generation, V = show what the snake sees,
S = save this brain for play.py, Esc = quit.
"""

import sys

import pygame

from brain_view import FAINT_TEXT, draw_brain, draw_progress
from play import BRAIN_FILE, FPS, TEXT_BAR, draw
from snake_ai.config import BoardConfig, SimConfig
from snake_ai.simulation import SnakeSimulation

SPEEDS = [1, 2, 5, 10, 50, 200]
SIDE_WIDTH = 800  # width in pixels of the part to the right of the game
GRAPH_HEIGHT = 200
HELP = "Space pause   Right one move   Up/Down speed   N next generation   V vision   S save"


def main() -> None:
    config = SimConfig(board=BoardConfig(tile_size=40.0))
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sim = SnakeSimulation(config, seed)

    pygame.init()
    board_px = int(config.board.board_px)
    height = board_px + TEXT_BAR
    screen = pygame.display.set_mode((board_px + SIDE_WIDTH, height))
    brain_panel = pygame.Rect(board_px, 0, SIDE_WIDTH, height - GRAPH_HEIGHT - 2)
    graph_panel = pygame.Rect(board_px, height - GRAPH_HEIGHT, SIDE_WIDTH, GRAPH_HEIGHT)
    pygame.display.set_caption("Snake training")
    font = pygame.font.Font(None, 26)
    small_font = pygame.font.Font(None, 19)
    clock = pygame.time.Clock()

    speed = 0  # position in SPEEDS
    paused = False
    show_rays = True
    printed = 0  # how many generations have been printed in the terminal
    running = True

    while running:
        seconds = clock.tick(FPS) / 1000

        # 1. Read the keyboard.
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_RIGHT:
                    paused = True
                    sim.step_tick()
                elif event.key == pygame.K_UP:
                    speed = min(speed + 1, len(SPEEDS) - 1)
                elif event.key == pygame.K_DOWN:
                    speed = max(speed - 1, 0)
                elif event.key == pygame.K_n:
                    while not sim.step_tick():
                        pass
                elif event.key == pygame.K_v:
                    show_rays = not show_rays
                elif event.key == pygame.K_s:
                    sim.active_brain.save(BRAIN_FILE)
                    pygame.display.set_caption(
                        f"Snake training - saved the brain from generation {sim.ga.generation}"
                    )

        # 2. Let time pass. Evolving takes a moment, so never count more than 0.05 seconds.
        if not paused:
            sim.update(min(seconds, 0.05), SPEEDS[speed])

        # 3. Print the results of each finished generation.
        for stats in sim.ga.history[printed:]:
            print(
                f"generation {stats.generation:3}:  most apples {stats.best_apples:3}"
                f"   average fitness {stats.avg_fitness:7.1f}"
            )
        printed = len(sim.ga.history)

        # 4. Draw the picture and show it.
        message = (
            f"Gen: {sim.ga.generation}   Record: {sim.all_time_best_apples}"
            f"   {'Paused' if paused else f'Speed: {SPEEDS[speed]}x'}"
        )
        draw(screen, font, sim.agent, message, show_rays)
        screen.blit(small_font.render(HELP, True, FAINT_TEXT), (40, board_px + 27))

        # 5. Show the brain working on the next move, and the learning graph.
        mouse = pygame.mouse.get_pos()
        _, activations = sim.active_brain.forward(sim.agent.sense())
        draw_brain(screen, small_font, brain_panel, sim.active_brain, activations, mouse)
        draw_progress(screen, small_font, graph_panel, sim.ga.history, mouse)
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
