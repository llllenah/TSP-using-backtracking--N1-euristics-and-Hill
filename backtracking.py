"""TSP solver using depth-first backtracking with heuristic candidate ordering."""

from typing import List, Callable
import time
import psutil

from graph import Graph


class TSPBacktracking:
    """Backtracking TSP solver with pluggable heuristic ordering and resource limits.

    The solver performs a depth-first search over all Hamiltonian cycle
    permutations.  Branches whose accumulated cost already exceeds
    *max_path_length* are pruned immediately.  The *heuristic* callable
    controls the order in which unvisited vertices are tried at each step,
    which can dramatically reduce the number of states explored.

    Execution is exposed as a Python generator via :meth:`solve_generator`
    so that a GUI can replay individual steps.
    """

    def __init__(self, graph: Graph, heuristic: Callable[[Graph, int, List[int], List[bool], float, float], List[int]],
                 max_path_length: int = 2000, time_limit: int = 1800, mem_limit: int = 1024**3):
        self.graph = graph
        self.n = graph.n_vertices
        self.max_path_length = max_path_length
        self.time_limit = time_limit
        self.mem_limit = mem_limit
        self.heuristic = heuristic
        self.visited = [False] * self.n
        self.path = []
        self.path_cost = 0.0
        self.found_solution = None
        self.dead_ends = 0
        self.generated_states = 0
        self.max_memory = 0
        self.start_time = 0.0

    def solve_generator(self, start: int):
        """Run the solver from *start* and yield state dicts at each decision point.

        Yields dicts with a ``'type'`` key.  Possible types:

        - ``'state'``             — about to choose the next vertex
        - ``'try'``               — committing to a candidate vertex
        - ``'backtrack'``         — reverting a bad choice
        - ``'solution_found'``    — a complete tour within budget was found
        - ``'dead_end'``          — tour cost exceeded budget at leaf
        - ``'no_solution_branch'``— all candidates exhausted in this branch
        - ``'limit_reached'``     — time or memory limit exceeded
        - ``'done'``              — final event carrying the best solution
        """
        self.start_time = time.time()
        self.visited = [False] * self.n
        self.path = [start]
        self.visited[start] = True
        self.path_cost = 0.0
        self.dead_ends = 0
        self.generated_states = 0
        self.max_memory = 0
        self.found_solution = None
        yield from self._backtrack_gen(1, start)
        final_cost = self.get_stats()['solution_cost'] if self.found_solution else float('inf')
        yield {'type': 'done', 'solution': self.found_solution, 'cost': final_cost}

    def _backtrack_gen(self, pos: int, curr: int):
        if self._check_limits():
            yield {'type': 'limit_reached'}
            return False
        self.generated_states += 1
        if pos == self.n:
            close = self.graph.get_weight(curr, self.path[0])
            total_cost = self.path_cost + close
            if total_cost <= self.max_path_length:
                self.found_solution = self.path[:] + [self.path[0]]
                yield {'type': 'solution_found', 'path': self.found_solution, 'cost': total_cost}
                return True
            else:
                self.dead_ends += 1
                yield {'type': 'dead_end', 'path': self.path, 'cost': total_cost}
                return False

        candidates = [v for v in range(self.n) if not self.visited[v]]
        candidates = self.heuristic(self.graph, curr, candidates, self.visited, self.path_cost, self.max_path_length)
        yield {'type': 'state', 'pos': pos, 'curr': curr, 'path': self.path[:], 'cost': self.path_cost, 'candidates': candidates}

        for next_v in candidates:
            edge = self.graph.get_weight(curr, next_v)
            new_cost = self.path_cost + edge
            if new_cost > self.max_path_length:
                continue
            self.visited[next_v] = True
            self.path.append(next_v)
            self.path_cost = new_cost
            yield {'type': 'try', 'next': next_v, 'new_cost': new_cost, 'path': self.path[:]}
            if (yield from self._backtrack_gen(pos + 1, next_v)):
                return True
            self.dead_ends += 1
            yield {'type': 'backtrack', 'from': next_v, 'path': self.path[:]}
            self.path.pop()
            self.path_cost -= edge
            self.visited[next_v] = False
        yield {'type': 'no_solution_branch'}
        return False

    def _check_limits(self) -> bool:
        if time.time() - self.start_time > self.time_limit: return True
        mem = psutil.Process().memory_info().rss
        self.max_memory = max(self.max_memory, mem)
        return mem > self.mem_limit

    def get_stats(self):
        cost = 0.0
        if self.found_solution is not None:
            cost = sum(self.graph.get_weight(self.found_solution[i], self.found_solution[i+1])
                       for i in range(len(self.found_solution)-1))
        return {
            'iterations': self.generated_states,
            'dead_ends': self.dead_ends,
            'generated_states': self.generated_states,
            'max_memory_mb': self.max_memory / (1024**2),
            'solution_cost': cost
        }