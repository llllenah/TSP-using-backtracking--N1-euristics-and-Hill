# tsp_backtracking.py
from typing import List, Optional, Callable
import time
import psutil
import sys
sys.setrecursionlimit(10000)

class TSPBacktracking:
    def __init__(self, graph, max_path_length: int = 2000, 
                 time_limit: int = 30 * 60, mem_limit: int = 1024 * 1024 * 1024,
                 heuristic: Optional[Callable] = None,
                 log_tree: bool = False):
        self.graph = graph
        self.n = graph.n_vertices
        self.max_path_length = max_path_length
        self.time_limit = time_limit
        self.mem_limit = mem_limit
        self.heuristic = heuristic  # Функція для сортування сусідів
        self.log_tree = log_tree  # Чи логувати дерево (тільки для малих графів)
        self.tree_nodes = []
        self.node_counter = 0  # Унікальний ID для вузлів

    def solve(self, start_vertex: int) -> Optional[List[int]]:
        self.start_time = time.time()
        self.visited = [False] * self.n
        self.path = [start_vertex]
        self.visited[start_vertex] = True
        self.path_cost = 0
        self.found_solution = None
        self.dead_ends = 0
        self.generated_states = 0
        self.max_memory = 0

        if self.log_tree:
            self._log_node(start_vertex, 0, None, "expand")

        self._backtrack(1, start_vertex)

        return self.found_solution

    def _backtrack(self, pos: int, current_vertex: int) -> bool:
        if self._check_limits():
            return False

        self.generated_states += 1

        # Якщо відвідали всі вершини
        if pos == self.n:
            closing_cost = self.graph.get_weight(current_vertex, self.path[0])
            if self.path_cost + closing_cost <= self.max_path_length:
                self.found_solution = self.path[:]
                self.found_solution.append(self.path[0])
                return True
            else:
                self.dead_ends += 1
                return False

        # Отримуємо невідвіданих сусідів
        candidates = [v for v in range(self.n) if not self.visited[v]]
        
        # Застосовуємо евристику для сортування кандидатів
        if self.heuristic:
            candidates = self.heuristic(self.graph, current_vertex, candidates, 
                                       self.visited, self.path_cost, self.max_path_length)

        # Пробуємо кожного кандидата
        for next_vertex in candidates:
            edge_cost = self.graph.get_weight(current_vertex, next_vertex)
            new_cost = self.path_cost + edge_cost

            # Відсікання за обмеженням
            if new_cost > self.max_path_length:
                continue

            # Розширення
            self.visited[next_vertex] = True
            self.path.append(next_vertex)
            self.path_cost = new_cost

            if self.log_tree:
                self._log_node(next_vertex, new_cost, current_vertex, "expand")

            # Рекурсивний виклик
            if self._backtrack(pos + 1, next_vertex):
                return True

            # Повернення (backtrack)
            self.dead_ends += 1
            if self.log_tree:
                self._log_node(next_vertex, self.path_cost, current_vertex, "backtrack")
            
            self.path.pop()
            self.path_cost -= edge_cost
            self.visited[next_vertex] = False

        return False

    def _log_node(self, vertex: int, cost: float, parent: Optional[int], action: str):
        """Логування вузла для візуалізації."""
        node_id = self.node_counter
        self.node_counter += 1
        
        node = {
            'id': node_id,
            'vertex': vertex,
            'cost': cost,
            'depth': len(self.path) - 1,
            'parent': parent,
            'action': action,  # 'expand' or 'backtrack'
            'path': self.path[:],
            'timestamp': len(self.tree_nodes)
        }
        self.tree_nodes.append(node)

    def _check_limits(self) -> bool:
        if time.time() - self.start_time > self.time_limit:
            return True
        process = psutil.Process()
        memory = process.memory_info().rss
        self.max_memory = max(self.max_memory, memory)
        return memory > self.mem_limit

    def get_stats(self):
        return {
            'iterations': self.generated_states,
            'dead_ends': self.dead_ends,
            'generated_states': self.generated_states,
            'max_memory_mb': self.max_memory / (1024 * 1024),
            'solution_length': len(self.found_solution) if self.found_solution else 0,
            'solution_cost': sum(self.graph.get_weight(self.found_solution[i], 
                                 self.found_solution[i+1]) 
                                 for i in range(len(self.found_solution)-1)) 
                            if self.found_solution else 0
        }