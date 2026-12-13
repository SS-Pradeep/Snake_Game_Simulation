"""See what clone, crossover and mutate do. Usage: python show_genes.py [seed]

These are tiny brains with 4 inputs and 3 outputs. Parent A is all 1s and
parent B is all 2s, so you can see where each of the child's numbers came from.
"""

import sys

import numpy as np

from snake_ai.neural_net import NeuralNetwork

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)


def show(title: str, brain: NeuralNetwork) -> None:
    print(title)
    for row in brain.weights[0]:
        print("   " + "  ".join(f"{number:5.2f}" for number in row))
    print()


parent_a = NeuralNetwork((4, 3), rng)
parent_b = NeuralNetwork((4, 3), rng)
parent_a.weights[0][:] = 1.0
parent_b.weights[0][:] = 2.0
show("Parent A", parent_a)
show("Parent B", parent_b)

child = NeuralNetwork.crossover(parent_a, parent_b, rng)
show("Child from crossover: each number comes from A or B", child)

mutant = child.clone()
mutant.mutate(rate=0.3, std=0.3, rng=rng)
show("Clone of the child, then mutated: a few numbers moved a little", mutant)

show("The child itself is unchanged, because the clone was a real copy", child)
