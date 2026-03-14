"""Weighted undirected graph for TSP experiments."""

from typing import Optional
import numpy as np
import random


class Graph:
    """Complete weighted undirected graph with randomly generated edge weights.

    Edge weights are integers drawn uniformly from [10, 30].
    """

    def __init__(self, n_vertices: int, seed: Optional[int] = None):
        """Create a complete graph with *n_vertices* nodes.

        Args:
            n_vertices: Number of vertices (cities).
            seed: Optional random seed for reproducibility.
        """
        self.n_vertices = n_vertices
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.adj_matrix = self._generate_random_weights()

    def _generate_random_weights(self) -> np.ndarray:
        """Build a symmetric adjacency matrix with random integer weights."""
        matrix = np.zeros((self.n_vertices, self.n_vertices))
        for i in range(self.n_vertices):
            for j in range(i + 1, self.n_vertices):
                weight = random.randint(10, 30)
                matrix[i][j] = matrix[j][i] = weight
        return matrix

    def get_weight(self, u: int, v: int) -> float:
        """Return the edge weight between vertices *u* and *v* (0 if u == v)."""
        return 0 if u == v else self.adj_matrix[u][v]