# tsp_backtracking.py (оновлений для логування проміжних шляхів)
from typing import List, Optional, Callable
import time
import sys
import copy
sys.setrecursionlimit(10000)

from heuristics import no_heuristic

class TSPBacktracking:
    """
    Бектрекінг для TSP з логуванням проміжних шляхів для анімації.
    """
    def __init__(self, graph, max_path_length: int = 2000, 
                 time_limit: int = 1800,
                 heuristic: Optional[Callable] = None,
                 log_intermediates: bool = False):  # Нова опція для логування
        self.graph = graph
        self.n = graph.n_vertices
        self.max_path_length = max_path_length
        self.time_limit = time_limit
        self.heuristic = heuristic or no_heuristic
        self.log_intermediates = log_intermediates
        self.intermediate_paths: List[List[int]] = []  # Лог проміжних шляхів
        self.start_time = None
        self.visited: List[bool] = [False] * self.n
        self.path: List[int] = []
        self.path_cost = 0.0
        self.found_solution: Optional[List[int]] = None
        self.dead_ends = 0
        self.generated_states = 0
        self.max_memory = 0

    def solve(self, start_vertex: int) -> Optional[List[int]]:
        self.start_time = time.time()
        self.visited = [False] * self.n
        self.path = [start_vertex]
        self.visited[start_vertex] = True
        self.path_cost = 0.0
        self.dead_ends = 0
        self.generated_states = 0
        self.max_memory = 0
        self.found_solution = None
        self.intermediate_paths = []  # Скидаємо лог
        
        if self.log_intermediates:
            self._log_path()  # Початковий стан
        
        self._backtrack(1, start_vertex)
        return self.found_solution

    def _backtrack(self, pos: int, current_vertex: int) -> bool:
        if self._check_limits():
            return False
        self.generated_states += 1
        if pos == self.n:
            closing_cost = self.graph.get_weight(current_vertex, self.path[0])
            if self.path_cost + closing_cost <= self.max_path_length:
                self.found_solution = self.path[:] + [self.path[0]]
                if self.log_intermediates:
                    self._log_path()
                return True
            self.dead_ends += 1
            return False
        candidates = [v for v in range(self.n) if not self.visited[v]]
        candidates = self.heuristic(self.graph, current_vertex, candidates, self.visited, 
                                    self.path_cost, self.max_path_length)
        for next_vertex in candidates:
            edge_cost = self.graph.get_weight(current_vertex, next_vertex)
            new_cost = self.path_cost + edge_cost
            if new_cost > self.max_path_length:
                continue
            self.visited[next_vertex] = True
            self.path.append(next_vertex)
            self.path_cost = new_cost
            if self.log_intermediates:
                self._log_path()  # Логуємо після додавання
            if self._backtrack(pos + 1, next_vertex):
                return True
            self.dead_ends += 1
            self.path.pop()
            self.path_cost -= edge_cost
            self.visited[next_vertex] = False
            if self.log_intermediates:
                self._log_path()  # Логуємо після backtrack
        return False

    def _log_path(self):
        """Логує копію поточного шляху."""
        self.intermediate_paths.append(copy.copy(self.path))

    def _check_limits(self) -> bool:
        if self.start_time is None:
            return False
        return time.time() - self.start_time > self.time_limit

    def get_intermediate_paths(self) -> List[List[int]]:
        """Повертає лог проміжних шляхів для анімації."""
        return self.intermediate_paths

    def get_stats(self):
        cost = 0.0
        if self.found_solution is not None:
            cost = sum(self.graph.get_weight(self.found_solution[i], self.found_solution[i+1]) 
                       for i in range(len(self.found_solution)-1))
        return {
            'iterations': self.generated_states,
            'dead_ends': self.dead_ends,
            'generated_states': self.generated_states,
            'max_memory_mb': 0,
            'solution_cost': cost
        }