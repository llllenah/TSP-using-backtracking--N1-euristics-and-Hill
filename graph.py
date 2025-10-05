# graph.py
import numpy as np
import random
from typing import Optional

class Graph:
    """Повний неорієнтований граф з випадковими вагами ребер."""
    def __init__(self, n_vertices: int, seed: Optional[int] = None):
        self.n_vertices = n_vertices
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.adj_matrix = self._generate_random_weights()

    def _generate_random_weights(self) -> np.ndarray:
        matrix = np.zeros((self.n_vertices, self.n_vertices))
        for i in range(self.n_vertices):
            for j in range(i + 1, self.n_vertices):
                weight = random.randint(10, 30)
                matrix[i][j] = matrix[j][i] = weight
        return matrix

    def get_weight(self, u: int, v: int) -> float:
        return 0 if u == v else self.adj_matrix[u][v]

    def get_neighbors(self, vertex: int) -> list[int]:
        return [i for i in range(self.n_vertices) if i != vertex]