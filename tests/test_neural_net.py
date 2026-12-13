# SPDX-License-Identifier: MIT
# Copyright (c) 2026 watchailearn / snake-ai-reels. All rights reserved.

"""Unit tests for ``snake_ai.neural_net``."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from snake_ai.neural_net import NeuralNetwork


def test_forward_shapes_and_tanh_bounds() -> None:
    """Verify output shape, activation list length, and ``[-1, 1]`` range."""
    rng = np.random.default_rng(7)
    net = NeuralNetwork((16, 16, 10, 3), rng=rng)
    inputs = rng.uniform(-1.0, 1.0, size=(16,)).astype(np.float32)

    out, acts = net.forward(inputs)
    assert out.shape == (3,)
    assert len(acts) == 4
    assert [a.shape for a in acts] == [(16,), (16,), (10,), (3,)]
    assert np.all(out >= -1.0) and np.all(out <= 1.0)


def test_forward_rejects_wrong_input_shape() -> None:
    """Verify mismatched input dimensions raise ``ValueError``."""
    net = NeuralNetwork((16, 8, 3), rng=np.random.default_rng(1))
    with pytest.raises(ValueError):
        net.forward(np.zeros((8,), dtype=np.float32))


def test_clone_and_mutation_independence() -> None:
    """Verify mutating a cloned network does not alter the original weights."""
    rng = np.random.default_rng(11)
    net = NeuralNetwork((16, 10, 3), rng=rng)
    orig_w0 = net.weights[0].copy()

    clone = net.clone()
    clone.mutate(rate=1.0, std=0.5, rng=rng)

    assert np.array_equal(net.weights[0], orig_w0)
    assert not np.array_equal(clone.weights[0], orig_w0)


def test_crossover_preserves_architecture() -> None:
    """Verify uniform crossover yields a valid network combining both parents."""
    rng = np.random.default_rng(21)
    parent_a = NeuralNetwork((16, 12, 3), rng=rng)
    parent_b = NeuralNetwork((16, 12, 3), rng=rng)
    child = NeuralNetwork.crossover(parent_a, parent_b, rng)

    assert child.layer_sizes == (16, 12, 3)
    for wc, wa, wb in zip(child.weights, parent_a.weights, parent_b.weights):
        assert np.all((wc == wa) | (wc == wb))


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Verify ``.npz`` checkpoint serialization preserves exact weights and output."""
    rng = np.random.default_rng(33)
    net = NeuralNetwork((16, 16, 10, 3), rng=rng)
    path = tmp_path / "brain.npz"
    net.save(path)

    loaded = NeuralNetwork.load(path, expected_layer_sizes=(16, 16, 10, 3))
    sample = rng.uniform(-1.0, 1.0, size=(16,)).astype(np.float32)
    out1, _ = net.forward(sample)
    out2, _ = loaded.forward(sample)
    assert np.allclose(out1, out2)
