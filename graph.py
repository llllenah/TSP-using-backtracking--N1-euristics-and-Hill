# graph.py
import numpy as np
import random
from typing import Optional

class Graph:
    def __init__(self, n_vertices: int, seed: Optional[int] = None):
        self.n_vertices = n_vertices
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.adj_matrix = self._generate_random_weights()

    def _generate_random_weights(self) -> np.ndarray:
        """Generate a complete undirected graph with random edge weights between 10 and 30."""
        matrix = np.zeros((self.n_vertices, self.n_vertices))
        for i in range(self.n_vertices):
            for j in range(i + 1, self.n_vertices):  # Тільки верхній трикутник
                weight = random.randint(10, 30)
                matrix[i][j] = weight
                matrix[j][i] = weight  # Симетрична матриця
        return matrix

    def get_weight(self, u: int, v: int) -> float:
        """Get edge weight between vertices u and v."""
        if u == v:
            return 0
        return self.adj_matrix[u][v]
    
    def get_neighbors(self, vertex: int) -> list:
        """Get all neighbors of a vertex."""
        return [i for i in range(self.n_vertices) if i != vertex]