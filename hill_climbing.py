"""TSP solver using hill climbing with 2-opt moves and random restarts."""

from typing import List, Optional
import random
import time
import psutil


class TSPHillClimbing:
    """Hill-climbing TSP solver with 2-opt neighborhood, sideways moves, and random restarts.

    Algorithm outline:
    1. Build an initial tour with the greedy nearest-neighbor heuristic.
    2. Iteratively swap pairs of edges (2-opt) to reduce tour cost.
    3. Accept sideways moves (equal cost) to escape plateaus, up to *max_sideways* per run.
    4. Restart from a random vertex when a local optimum is reached, up to *max_restarts* times.
    5. Return the best tour found across all restarts.

    Execution is exposed as a Python generator via :meth:`solve_generator`
    so that a GUI can replay individual steps.
    """

    def __init__(self, graph, max_path_length: int = 2000, max_sideways: int = 100,
                 max_restarts: int = 10, time_limit: int = 1800, mem_limit: int = 1024**3):
        self.graph = graph
        self.n = graph.n_vertices
        self.max_path_length = max_path_length
        self.max_sideways = max_sideways
        self.max_restarts = max_restarts
        self.time_limit = time_limit
        self.mem_limit = mem_limit
        self.iterations = 0
        self.dead_ends = 0
        self.generated_states = 0
        self.max_memory = 0
        self.restarts_used = 0
        self.start_time = 0.0

    def solve_generator(self, start: int):
        self.start_time = time.time()
        self.iterations = 0
        self.dead_ends = 0
        self.generated_states = 0
        self.max_memory = 0
        self.restarts_used = 0
        best_sol = None
        best_cost = float('inf')
        for r in range(self.max_restarts):
            if self._check_limits(): 
                yield {'type': 'limit_reached'}
                break
            self.restarts_used += 1
            restart_start = start if r == 0 else random.randint(0, self.n-1)
            yield {'type': 'restart', 'num': r+1, 'start': restart_start}
            curr = self._nearest_neighbor_path(restart_start)
            if not curr or self._cost(curr) > self.max_path_length:
                yield {'type': 'invalid_initial', 'path': curr}
                continue
            curr_cost = self._cost(curr)
            self.generated_states += 1
            yield {'type': 'initial_path', 'path': curr, 'cost': curr_cost}
            if curr_cost < best_cost:
                best_cost = curr_cost
                best_sol = curr[:]
            sideways = 0
            it = 0
            while it < 1000:
                if self._check_limits(): 
                    yield {'type': 'limit_reached'}
                    break
                self.iterations += 1
                it += 1
                neighs = self._get_neighbors(curr)
                neighs = sorted(neighs, key=lambda neigh: self._cost(neigh))
                yield {'type': 'neighbors_generated', 'num': len(neighs)}
                best_neigh = None
                best_neigh_cost = curr_cost
                for neigh in neighs:
                    self.generated_states += 1
                    c = self._cost(neigh)
                    if c < best_neigh_cost:
                        best_neigh = neigh
                        best_neigh_cost = c
                        sideways = 0
                        yield {'type': 'better_neighbor', 'neigh': neigh, 'cost': c}
                        break
                    elif c == best_neigh_cost and sideways < self.max_sideways:
                        best_neigh = neigh
                        sideways += 1
                        yield {'type': 'sideways_move', 'neigh': neigh, 'cost': c, 'sideways_count': sideways}
                if best_neigh:
                    curr = best_neigh
                    curr_cost = best_neigh_cost
                    yield {'type': 'update_path', 'path': curr, 'cost': curr_cost}
                    if curr_cost < best_cost:
                        best_cost = curr_cost
                        best_sol = curr[:]
                else:
                    self.dead_ends += 1
                    yield {'type': 'local_optimum', 'path': curr, 'cost': curr_cost}
                    break
                if best_cost < self.max_path_length * 0.95: break
        if best_sol and best_cost <= self.max_path_length:
            yield {'type': 'final_solution', 'path': best_sol, 'cost': best_cost}
        else:
            yield {'type': 'no_solution'}
        yield {'type': 'done', 'solution': best_sol, 'cost': best_cost}

    def _nearest_neighbor_path(self, start: int) -> Optional[List[int]]:
        path = [start]
        visited = {start}
        curr = start
        while len(path) < self.n:
            unvis = [v for v in range(self.n) if v not in visited]
            if not unvis: break
            nearest = min(unvis, key=lambda v: self.graph.get_weight(curr, v))
            path.append(nearest)
            visited.add(nearest)
            curr = nearest
        path.append(start)
        cost = self._cost(path)
        if cost <= self.max_path_length:
            return path
        else:
            return None

    def _get_neighbors(self, path: List[int]) -> List[List[int]]:
        neighs = []
        n = len(path) - 1
        if n <= 20:
            indices = [(i, j) for i in range(n-1) for j in range(i+2, n)]
        else:
            indices = []
            for _ in range(min(200, (n*(n-3))//2)):
                i = random.randint(0, n-3)
                j = random.randint(i+2, n-1)
                indices.append((i, j))
        for i, j in indices:
            neigh = path[:i+1] + path[i+1:j][::-1] + path[j:]
            neighs.append(neigh)
        return neighs

    def _cost(self, path: List[int]) -> float:
        return sum(self.graph.get_weight(path[i], path[i+1]) for i in range(len(path)-1))

    def _check_limits(self) -> bool:
        if time.time() - self.start_time > self.time_limit: return True
        mem = psutil.Process().memory_info().rss
        self.max_memory = max(self.max_memory, mem)
        return mem > self.mem_limit

    def get_stats(self):
        return {
            'iterations': self.iterations,
            'dead_ends': self.dead_ends,
            'generated_states': self.generated_states,
            'max_memory_mb': self.max_memory / (1024**2),
            'restarts_used': self.restarts_used
        }