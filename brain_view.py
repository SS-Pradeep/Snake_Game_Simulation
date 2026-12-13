"""Draw the brain while it thinks, and a graph of how the training is going."""

import math

import numpy as np
import pygame

from snake_ai.evolution import GenerationStats
from snake_ai.neural_net import FloatArray, NeuralNetwork

Color = tuple[int, int, int]

PANEL = (22, 25, 34)
TEXT = (235, 238, 245)
FAINT_TEXT = (150, 157, 175)
GRID = (48, 53, 68)
POSITIVE = (51, 140, 237)  # blue
NEGATIVE = (235, 98, 99)  # red
ZERO = (75, 80, 94)  # gray

NEURON_RADIUS = 9
WEAKEST_LINE = 0.15  # weaker signals are hidden, or you would see 446 lines at once

DIRECTIONS = ["back-left", "left", "front-left", "ahead", "front-right", "right", "back-right"]
INPUT_LABELS = (
    [f"obstacle {name}" for name in DIRECTIONS]
    + [f"apple {name}" for name in DIRECTIONS]
    + ["apple ahead / behind", "apple right / left"]
)
MOVE_LABELS = ["LEFT", "STRAIGHT", "RIGHT"]


def blend(start: Color, end: Color, amount: float) -> Color:
    """Mix two colors. 0 gives start, 1 gives end."""
    return tuple(int(a + (b - a) * amount) for a, b in zip(start, end))


def value_color(value: float, zero: Color) -> Color:
    """Blue for positive, red for negative, and closer to the zero color when weak."""
    return blend(zero, POSITIVE if value > 0 else NEGATIVE, min(1.0, abs(value)))


def neuron_positions(layer_sizes: tuple[int, ...], area: pygame.Rect) -> list[list[tuple[int, int]]]:
    """Place every layer in its own column, from left to right."""
    row_height = area.height / max(layer_sizes)
    columns = []
    for layer, size in enumerate(layer_sizes):
        x = area.left + area.width * layer / (len(layer_sizes) - 1)
        gap = row_height * (2.5 if size == 3 else 1.0)  # spread the 3 moves out
        top = area.centery - gap * (size - 1) / 2
        columns.append([(int(x), int(top + gap * i)) for i in range(size)])
    return columns


def draw_brain(
    screen: pygame.Surface,
    font: pygame.font.Font,
    panel: pygame.Rect,
    brain: NeuralNetwork,
    activations: list[FloatArray],
    mouse: tuple[int, int],
) -> None:
    """Draw every neuron and the strongest signals between them.

    activations is the second thing that brain.forward() returns: the values of every layer.
    """
    pygame.draw.rect(screen, PANEL, panel)

    def write(text: str, x: int, y: int, color: Color, align: str = "left") -> None:
        image = font.render(text, True, color)
        screen.blit(image, image.get_rect(**{f"mid{align}": (x, y)}))

    area = pygame.Rect(panel.left + 205, panel.top + 62, panel.width - 355, panel.height - 72)
    columns = neuron_positions(brain.layer_sizes, area)

    # Which neuron is the mouse on, if any?
    hovered = None
    for layer, column in enumerate(columns):
        for i, center in enumerate(column):
            if math.dist(center, mouse) <= NEURON_RADIUS + 3:
                hovered = (layer, i)

    # 1. The signals. A signal is the neuron's value times the weight of the connection.
    lines = []
    for layer, weights in enumerate(brain.weights):
        signals = activations[layer][:, np.newaxis] * weights
        for i, j in np.ndindex(signals.shape):
            if hovered is not None and hovered not in ((layer, i), (layer + 1, j)):
                continue
            signal = float(signals[i, j])
            if abs(signal) >= (WEAKEST_LINE if hovered is None else 0.02):
                lines.append((abs(signal), signal, columns[layer][i], columns[layer + 1][j]))
    for strength, signal, start, end in sorted(lines):  # strongest last, so it ends up on top
        width = 3 if strength > 0.8 else 2 if strength > 0.4 else 1
        # When you point at a neuron, even its weak signals are drawn clearly.
        zero = PANEL if hovered is None else ZERO
        pygame.draw.line(screen, value_color(signal, zero), start, end, width)

    # 2. The neurons.
    for column, values in zip(columns, activations):
        for center, value in zip(column, values):
            pygame.draw.circle(screen, PANEL, center, NEURON_RADIUS + 2)
            pygame.draw.circle(screen, value_color(float(value), ZERO), center, NEURON_RADIUS)

    # 3. The names and numbers of the inputs and the moves.
    for (x, y), label, value in zip(columns[0], INPUT_LABELS, activations[0]):
        color = TEXT if abs(value) >= 0.3 else FAINT_TEXT
        write(label, x - 62, y, color, "right")
        write(f"{float(value):z.2f}", x - 18, y, color, "right")  # z turns -0.00 into 0.00
    best = int(np.argmax(activations[-1]))
    for i, ((x, y), label, value) in enumerate(zip(columns[-1], MOVE_LABELS, activations[-1])):
        if i == best:
            pygame.draw.circle(screen, TEXT, (x, y), NEURON_RADIUS + 4, 2)
        write(label, x + 22, y - 8, TEXT if i == best else FAINT_TEXT)
        note = "  next move" if i == best else ""
        write(f"{float(value):+z.2f}{note}", x + 22, y + 9, TEXT if i == best else FAINT_TEXT)

    # 4. The headings and the color key.
    write("THE BRAIN", panel.left + 20, panel.top + 18, TEXT)
    key_x = panel.left + 120
    for name, color in (("positive", POSITIVE), ("near zero", ZERO), ("negative", NEGATIVE)):
        pygame.draw.circle(screen, color, (key_x, panel.top + 18), 6)
        write(name, key_x + 12, panel.top + 18, FAINT_TEXT)
        key_x += 95
    write("point at a neuron to see its connections", panel.right - 20, panel.top + 18, FAINT_TEXT, "right")
    headings = ["what it sees"] + ["thinking"] * (len(columns) - 2) + ["what it does"]
    for column, heading in zip(columns, headings):
        image = font.render(heading, True, FAINT_TEXT)
        screen.blit(image, image.get_rect(center=(column[0][0], panel.top + 44)))


def round_step(highest: float) -> float:
    """Choose a tidy distance between grid lines: 1, 2 or 5 followed by zeros."""
    rough = max(highest, 1.0) / 3
    power = 10 ** math.floor(math.log10(rough))
    return next(power * n for n in (1, 2, 5, 10) if power * n >= rough)


def draw_progress(
    screen: pygame.Surface,
    font: pygame.font.Font,
    panel: pygame.Rect,
    history: list[GenerationStats],
    mouse: tuple[int, int],
) -> None:
    """Draw a line graph of the average fitness of every finished generation."""
    pygame.draw.rect(screen, PANEL, panel)

    def write(text: str, color: Color, **where: tuple[int, int]) -> None:
        image = font.render(text, True, color)
        screen.blit(image, image.get_rect(**where))

    write("LEARNING: average fitness of each generation", TEXT, midleft=(panel.left + 20, panel.top + 18))
    if not history:
        write("The graph starts when generation 1 is finished", FAINT_TEXT, center=panel.center)
        return

    plot = pygame.Rect(panel.left + 70, panel.top + 42, panel.width - 150, panel.height - 78)
    step = round_step(max(stats.avg_fitness for stats in history))
    top_value = step * math.ceil(max(stats.avg_fitness for stats in history) / step)
    top_value = max(top_value, step)

    # 1. Grid lines with their values.
    for i in range(round(top_value / step) + 1):
        y = plot.bottom - plot.height * i * step / top_value
        pygame.draw.line(screen, GRID, (plot.left, y), (plot.right, y))
        write(f"{i * step:,.0f}", FAINT_TEXT, midright=(plot.left - 10, y))

    # 2. One point per generation, joined by a line.
    gaps = max(1, len(history) - 1)
    points = [
        (
            plot.left + plot.width * i / gaps,
            plot.bottom - plot.height * stats.avg_fitness / top_value,
        )
        for i, stats in enumerate(history)
    ]
    if len(points) > 1:
        pygame.draw.lines(screen, POSITIVE, False, points, 2)
        write(f"generation {history[-1].generation}", FAINT_TEXT, midtop=(plot.right, plot.bottom + 10))
    write("generation 1", FAINT_TEXT, midtop=(plot.left, plot.bottom + 10))
    pygame.draw.circle(screen, PANEL, points[-1], 7)
    pygame.draw.circle(screen, POSITIVE, points[-1], 5)
    write(f"{history[-1].avg_fitness:,.0f}", TEXT, midleft=(points[-1][0] + 12, points[-1][1]))

    # 3. Details of the generation under the mouse.
    if plot.inflate(20, 20).collidepoint(mouse):
        i = min(range(len(points)), key=lambda i: abs(points[i][0] - mouse[0]))
        x, y = points[i]
        pygame.draw.line(screen, FAINT_TEXT, (x, plot.top), (x, plot.bottom))
        pygame.draw.circle(screen, PANEL, (x, y), 7)
        pygame.draw.circle(screen, TEXT, (x, y), 5)
        stats = history[i]
        text = (
            f"generation {stats.generation}:  average {stats.avg_fitness:,.0f},"
            f"  most apples {stats.best_apples}"
        )
        write(text, TEXT, midright=(panel.right - 20, panel.top + 18))
