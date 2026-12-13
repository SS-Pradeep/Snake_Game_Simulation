"""The snake's brain: a small neural network made only with NumPy."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]  # an array of decimal numbers


class NeuralNetwork:
    """Layers of neurons, where every neuron is connected to the whole layer before it."""

    def __init__(
        self,
        layer_sizes: tuple[int, ...],
        rng: np.random.Generator | None = None,
    ) -> None:
        """Create a brain with random weights, so it knows nothing yet."""
        if len(layer_sizes) < 2:
            raise ValueError("A network needs at least an input layer and an output layer.")
        if rng is None:
            rng = np.random.default_rng()

        self.layer_sizes = tuple(layer_sizes)
        self.weights: list[FloatArray] = []
        self.biases: list[FloatArray] = []

        # (16, 16, 10, 3) gives three pairs: 16 -> 16, 16 -> 10 and 10 -> 3.
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            # Bigger layers get smaller weights, so the sums don't grow too large.
            spread = np.sqrt(2.0 / (n_in + n_out))
            self.weights.append(rng.normal(0.0, spread, size=(n_in, n_out)).astype(np.float32))
            self.biases.append(np.zeros(n_out, dtype=np.float32))

    def forward(self, inputs: FloatArray) -> tuple[FloatArray, list[FloatArray]]:
        """Think once. Returns the output scores, and the values of every layer."""
        values = np.asarray(inputs, dtype=np.float32)
        if values.shape != (self.layer_sizes[0],):
            raise ValueError(f"Expected {self.layer_sizes[0]} inputs, got shape {values.shape}.")

        activations = [values]
        for weights, biases in zip(self.weights, self.biases):
            # Multiply by the weights, add up, add the bias, then squash to between -1 and 1.
            values = np.tanh(values @ weights + biases).astype(np.float32)
            activations.append(values)
        return values, activations

    def clone(self) -> NeuralNetwork:
        """Return a separate copy. Changing the copy never changes the original."""
        return copy.deepcopy(self)

    def mutate(self, rate: float, std: float, rng: np.random.Generator) -> None:
        """Change some of this brain's own numbers by a small random amount.

        rate: the chance that each number changes (how many)
        std: the typical size of a change (how much)
        """
        for weights, biases in zip(self.weights, self.biases):
            for numbers in (weights, biases):
                chosen = rng.random(numbers.shape) < rate  # True where a number will change
                if not chosen.any():
                    continue
                noise = rng.normal(0.0, std, size=numbers.shape).astype(np.float32)
                numbers[chosen] += noise[chosen]
                np.clip(numbers, -4.0, 4.0, out=numbers)  # stop numbers growing forever

    @classmethod
    def crossover(
        cls,
        parent_a: NeuralNetwork,
        parent_b: NeuralNetwork,
        rng: np.random.Generator,
    ) -> NeuralNetwork:
        """Make a child that takes each number from one parent or the other, 50/50."""
        if parent_a.layer_sizes != parent_b.layer_sizes:
            raise ValueError("Both parents must have the same layer sizes.")

        child = parent_a.clone()
        for layer in range(len(child.weights)):
            for child_numbers, b_numbers in (
                (child.weights[layer], parent_b.weights[layer]),
                (child.biases[layer], parent_b.biases[layer]),
            ):
                from_b = rng.random(child_numbers.shape) >= 0.5
                child_numbers[from_b] = b_numbers[from_b]
        return child

    def save(self, path: Path) -> None:
        """Write this brain to a file. The name should end in .npz."""
        path.parent.mkdir(parents=True, exist_ok=True)
        contents = {"layer_sizes": np.array(self.layer_sizes, dtype=np.int32)}
        for layer in range(len(self.weights)):
            contents[f"w_{layer}"] = self.weights[layer]
            contents[f"b_{layer}"] = self.biases[layer]
        np.savez_compressed(path, **contents)

    @classmethod
    def load(
        cls,
        path: Path,
        expected_layer_sizes: tuple[int, ...] | None = None,
    ) -> NeuralNetwork:
        """Read a brain from a file, and check that it is complete and the right shape."""
        if not path.exists():
            raise FileNotFoundError(f"There is no saved brain at {path}")

        # allow_pickle=False means the file can only hold numbers, never code that would run.
        with np.load(path, allow_pickle=False) as file:
            if "layer_sizes" not in file:
                raise ValueError(f"{path} is not a saved brain: layer_sizes is missing.")
            layer_sizes = tuple(int(size) for size in file["layer_sizes"])
            if expected_layer_sizes is not None and layer_sizes != expected_layer_sizes:
                raise ValueError(f"Expected layers {expected_layer_sizes}, found {layer_sizes}.")

            brain = cls(layer_sizes)  # starts random, then every number is replaced below
            for layer in range(len(brain.weights)):
                for name, numbers in (
                    (f"w_{layer}", brain.weights[layer]),
                    (f"b_{layer}", brain.biases[layer]),
                ):
                    if name not in file:
                        raise ValueError(f"{path} is incomplete: {name} is missing.")
                    saved = file[name]
                    if saved.shape != numbers.shape:
                        raise ValueError(f"{name} has shape {saved.shape}, not {numbers.shape}.")
                    numbers[:] = saved
        return brain
