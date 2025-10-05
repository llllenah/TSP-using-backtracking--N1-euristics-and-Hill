# tsp_hill_climbing.py
from typing import List, Optional
import time
import random
import copy
class TSPHillClimbing:
    """АЛП з логуванням проміжних шляхів."""
    def __init__(self, graph, max_path_length: int = 2000, 
                 max_sideways: int = 100, max_restarts: int = 10,
                 time_limit: int = 1800, log_intermediates: bool = False):
        self.graph = graph
        self.n = graph.n_vertices
        self.max_path_length = max_path_length
        self.max_sideways = max_sideways
        self.max_restarts = max_restarts
        self.time_limit = time_limit
        self.log_intermediates = log_intermediates
        self.intermediate_paths: List[List[int]] = []
        self.iterations = 0
        self.dead_ends = 0
        self.generated_states = 0
        self.max_memory = 0
        self.restarts_used = 0
        self.start_time = None

    def solve(self, start_vertex: int) -> Optional[List[int]]:
        self.start_time = time.time()
        self.iterations = 0
        self.dead_ends = 0
        self.generated_states = 0
        self.max_memory = 0
        self.restarts_used = 0
        self.intermediate_paths = []
        best_solution = None
        best_cost = float('inf')
        for restart in range(self.max_restarts):
            if self._check_limits():
                break
            self.restarts_used = restart + 1
            current = self._nearest_neighbor_path(start_vertex if restart == 0 else random.randint(0, self.n-1))
            if not current or self._cost(current) > self.max_path_length:
                continue
            if self.log_intermediates:
                self.intermediate_paths.append(copy.copy(current))
            current_cost = self._cost(current)
            self.generated_states += 1
            if current_cost < best_cost:
                best_cost = current_cost
                best_solution = current[:]
            sideways = 0
            iter_count = 0
            max_iter = 1000
            while iter_count < max_iter:
                if self._check_limits():
                    break
                self.iterations += 1
                iter_count += 1
                neighbors = self._get_neighbors(current)
                best_neighbor = None
                best_neighbor_cost = current_cost
                for neighbor in neighbors:
                    self.generated_states += 1
                    cost = self._cost(neighbor)
                    if cost < best_neighbor_cost:
                        best_neighbor = neighbor
                        best_neighbor_cost = cost
                        sideways = 0
                        break
                    elif cost == best_neighbor_cost and sideways < self.max_sideways:
                        best_neighbor = neighbor
                        sideways += 1
                if best_neighbor:
                    current = best_neighbor
                    current_cost = best_neighbor_cost
                    if self.log_intermediates:
                        self.intermediate_paths.append(copy.copy(current))
                    if current_cost < best_cost:
                        best_cost = current_cost
                        best_solution = current[:]
                else:
                    self.dead_ends += 1
                    break
                if best_cost < self.max_path_length * 0.95:
                    break
        return best_solution if best_solution and best_cost <= self.max_path_length else None

    def _nearest_neighbor_path(self, start: int) -> Optional[List[int]]:
        path = [start]
        visited = {start}
        current = start
        while len(path) < self.n:
            unvisited = [v for v in range(self.n) if v not in visited]
            if not unvisited:
                break
            nearest = min(unvisited, key=lambda v: self.graph.get_weight(current, v))
            path.append(nearest)
            visited.add(nearest)
            current = nearest
        path.append(start)
        return path if self._cost(path) <= self.max_path_length else None

    def _get_neighbors(self, path: List[int]) -> List[List[int]]:
        """Генерує сусідів за 2-opt swaps."""
        neighbors = []
        n = len(path) - 1
        if n > 20:
            max_neighbors = min(200, (n * (n-3)) // 2)
            indices = []
            for _ in range(max_neighbors):
                i = random.randint(0, n-3)
                j = random.randint(i + 2, n - 1)
                indices.append((i, j))
        else:
            indices = [(i, j) for i in range(n-2) for j in range(i+2, n)]
        for i, j in indices:
            neighbor = path[:i+1] + path[i+1:j+1][::-1] + path[j+1:]
            neighbors.append(neighbor)
        return neighbors

    def _cost(self, path: List[int]) -> float:
        return sum(self.graph.get_weight(path[i], path[i+1]) for i in range(len(path)-1))

    def get_intermediate_paths(self) -> List[List[int]]:
        """Повертає лог проміжних шляхів."""
        return self.intermediate_paths

    def _check_limits(self) -> bool:
        if self.start_time is None:
            return False
        return time.time() - self.start_time > self.time_limit

    def get_stats(self):
        return {
            'iterations': self.iterations,
            'dead_ends': self.dead_ends,
            'generated_states': self.generated_states,
            'max_memory_mb': 0,  # Спрощено
            'restarts_used': self.restarts_used
        }