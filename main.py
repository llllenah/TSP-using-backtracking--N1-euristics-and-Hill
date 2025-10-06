import numpy as np
import random
from typing import List, Optional, Callable
import time
import sys
import psutil
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading

sys.setrecursionlimit(10000)

class Graph:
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

# Heuristics (без змін)
def n1_heuristic(graph, curr: int, candidates: List[int], visited: List[bool], cost: float, max_cost: float) -> List[int]:
    return sorted(candidates, key=lambda v: graph.get_weight(curr, v))

def custom_heuristic(graph, curr: int, candidates: List[int], visited: List[bool], cost: float, max_cost: float) -> List[int]:
    if not candidates: return candidates
    evals = []
    for v in candidates:
        edge = graph.get_weight(curr, v)
        unvis = [u for u in range(graph.n_vertices) if not visited[u] and u != v]
        avg_to_unvis = sum(graph.get_weight(v, u) for u in unvis) / len(unvis) if unvis else 0
        prio = edge + 0.5 * avg_to_unvis
        if cost + edge > max_cost: prio = float('inf')
        evals.append((prio, v))
    evals.sort()
    return [v for _, v in evals]

# Виправлений TSPBacktracking
class TSPBacktracking:
    def __init__(self, graph, max_path_length: int = 2000, time_limit: int = 1800, mem_limit: int = 1024**3,
                 heuristic: Optional[Callable] = None):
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
        # Виправлено: безпечний доступ до get_stats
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
        if self.heuristic:
            candidates = self.heuristic(self.graph, curr, candidates, self.visited, self.path_cost, self.max_path_length)
        # Для АНП "AS IS" — без сортування, просто range порядок
        yield {'type': 'state', 'pos': pos, 'curr': curr, 'path': self.path[:], 'cost': self.path_cost, 'candidates': candidates}

        use_bound = self.heuristic is not None  # Без bound для AS IS
        for next_v in candidates:
            edge = self.graph.get_weight(curr, next_v)
            new_cost = self.path_cost + edge
            if use_bound and new_cost > self.max_path_length:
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

# TSPHillClimbing (без змін, як у оригіналі)
class TSPHillClimbing:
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

# Visualization function (без змін)
def plot_tsp_state(fig, ax, graph, path, candidates=None, title="TSP State", show_weights=True):
    ax.clear()
    n = graph.n_vertices
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {i: (np.cos(a), np.sin(a)) for i, a in enumerate(angles)}
    
    for i in range(n):
        for j in range(i + 1, n):
            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            w = graph.get_weight(i, j)
            if w > 0:
                ax.plot(x, y, 'lightgray', lw=0.3, alpha=0.3, zorder=1)
                if show_weights:
                    mid_x = (x[0] + x[1]) / 2
                    mid_y = (y[0] + y[1]) / 2
                    ax.text(mid_x, mid_y, str(int(w)), fontsize=6, color='gray', alpha=0.5, ha='center', va='center', zorder=2)
    
    cost = 0
    if path:
        for k in range(len(path) - 1):
            i, j = path[k], path[k + 1]
            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            w = graph.get_weight(i, j)
            cost += w
            ax.annotate('', xy=(x[1], y[1]), xytext=(x[0], y[0]),
                        arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.7), zorder=3)
            mid_x = (x[0] + x[1]) / 2
            mid_y = (y[0] + y[1]) / 2
            ax.text(mid_x, mid_y, str(int(w)), fontsize=8, color='red', ha='center', va='center', zorder=4)
    
    for i in range(n):
        x, y = pos[i]
        if path and i == path[0]:
            ax.scatter(x, y, s=300, c='lightgreen', edgecolors='darkgreen', lw=2, zorder=5)
            ax.text(x, y, str(i), fontsize=10, ha='center', va='center', fontweight='bold', zorder=6)
        elif path and i in path:
            ax.scatter(x, y, s=200, c='yellow', edgecolors='orange', lw=1.5, zorder=4)
            ax.text(x, y, str(i), fontsize=8, ha='center', va='center', zorder=6)
        else:
            ax.scatter(x, y, s=100, c='lightgray', edgecolors='gray', lw=1, zorder=2)
            ax.text(x, y, str(i), fontsize=6, ha='center', va='center', zorder=6)
    
    if candidates:
        for c in candidates:
            x, y = pos[c]
            ax.scatter(x, y, s=150, c='blue', alpha=0.5, zorder=4)
    
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    fig.canvas.draw()

# Виправлений TSPApp
class TSPApp:
    def __init__(self, root):
        self.root = root
        self.root.title("TSP Solver App with Step-by-Step Visualization")
        
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TLabel', font=('Helvetica', 10))
        style.configure('TButton', font=('Helvetica', 10), padding=6)
        style.configure('TCombobox', font=('Helvetica', 10))
        
        main_frame = ttk.Frame(root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        input_frame = ttk.LabelFrame(main_frame, text="Settings", padding="10")
        input_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(input_frame, text="N vertices:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.entry_n_vert = ttk.Entry(input_frame)
        self.entry_n_vert.insert(0, "10")
        self.entry_n_vert.grid(row=0, column=1, sticky=tk.EW, pady=2)
        
        ttk.Label(input_frame, text="Max path length:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.entry_max_path = ttk.Entry(input_frame)
        self.entry_max_path.insert(0, "2000")
        self.entry_max_path.grid(row=1, column=1, sticky=tk.EW, pady=2)
        
        ttk.Label(input_frame, text="Time limit (sec):").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.entry_time_limit = ttk.Entry(input_frame)
        self.entry_time_limit.insert(0, "1800")
        self.entry_time_limit.grid(row=2, column=1, sticky=tk.EW, pady=2)
        
        ttk.Label(input_frame, text="Memory limit (MB):").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.entry_mem_limit = ttk.Entry(input_frame)
        self.entry_mem_limit.insert(0, "1024")
        self.entry_mem_limit.grid(row=3, column=1, sticky=tk.EW, pady=2)
        
        ttk.Label(input_frame, text="Algorithm:").grid(row=4, column=0, sticky=tk.W, pady=2)
        self.algo_var = tk.StringVar(value="ANP N1 (given heuristic)")
        algos = ["ANP AS IS (no heuristic)", "ANP N1 (given heuristic)", "ANP Custom (own heuristic)", "ALP Hill Climbing"]
        self.algo_combo = ttk.Combobox(input_frame, textvariable=self.algo_var, values=algos, state='readonly')
        self.algo_combo.grid(row=4, column=1, sticky=tk.EW, pady=2)
        
        input_frame.columnconfigure(1, weight=1)
        
        buttons_frame = ttk.Frame(main_frame, padding="5")
        buttons_frame.pack(fill=tk.X, pady=5)
        
        self.btn_run = ttk.Button(buttons_frame, text="Start / Restart", command=self.start_solver)
        self.btn_run.pack(side=tk.LEFT, padx=5)
        
        self.btn_prev = ttk.Button(buttons_frame, text="Previous Step", state=tk.DISABLED, command=self.prev_step)
        self.btn_prev.pack(side=tk.LEFT, padx=5)
        
        self.btn_next = ttk.Button(buttons_frame, text="Next Step", state=tk.DISABLED, command=self.next_step)
        self.btn_next.pack(side=tk.LEFT, padx=5)
        
        self.btn_end = ttk.Button(buttons_frame, text="Go to End", state=tk.DISABLED, command=self.go_to_end)
        self.btn_end.pack(side=tk.LEFT, padx=5)
        
        log_frame = ttk.LabelFrame(main_frame, text="Log and Statistics", padding="5")
        log_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.text_log = scrolledtext.ScrolledText(log_frame, height=10, width=50, font=('Consolas', 9))
        self.text_log.pack(fill=tk.BOTH, expand=True)
        
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=main_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.graph = None
        self.solver = None
        self.states = []
        self.current_step = -1
        self.current_path = []

    def start_solver(self):
        try:
            n_vert = int(self.entry_n_vert.get())
            if n_vert <= 0:
                raise ValueError("Number of vertices must be positive")
            if n_vert > 20:
                messagebox.showwarning("Warning", "For visualization, n_vertices >20 may be slow. Use small n.")
            max_path = int(self.entry_max_path.get())
            if max_path <= 0:
                raise ValueError("Max path length must be positive")
            time_limit = int(self.entry_time_limit.get())
            if time_limit <= 0:
                raise ValueError("Time limit must be positive")
            mem_limit = int(self.entry_mem_limit.get()) * (1024**2)
            if mem_limit <= 0:
                raise ValueError("Memory limit must be positive")
            algo_name = self.algo_var.get()
            
            self.graph = Graph(n_vert, seed=42)
            self.start = random.randint(0, n_vert - 1)
            self.solver = None  # Скидаємо перед ініціалізацією
            self.text_log.delete(1.0, tk.END)
            self.text_log.insert(tk.END, f"Starting {algo_name} from vertex {self.start}\n")
            self.text_log.insert(tk.END, "Note: Edge weights are visible (gray: all edges, red: path edges).\n")
            self.text_log.insert(tk.END, "Path cost is the sum of weights along the red path edges.\n\n")
            
            if "ANP" in algo_name:
                heuristic = None
                if "N1" in algo_name:
                    heuristic = n1_heuristic
                elif "Custom" in algo_name:
                    heuristic = custom_heuristic
                self.solver = TSPBacktracking(self.graph, max_path, time_limit=time_limit, mem_limit=mem_limit, heuristic=heuristic)
                gen = self.solver.solve_generator(self.start)
            else:
                self.solver = TSPHillClimbing(self.graph, max_path, time_limit=time_limit, mem_limit=mem_limit)
                gen = self.solver.solve_generator(self.start)
            
            self.states = []
            for state in gen:
                self.states.append(state)
            
            self.current_step = 0
            self.current_path = [self.start]
            self.btn_next.config(state=tk.NORMAL)
            self.btn_end.config(state=tk.NORMAL)
            self.btn_prev.config(state=tk.DISABLED)
            if self.states:
                self.show_state(self.states[0])
            else:
                self.text_log.insert(tk.END, "No states generated. Try different parameters.\n")
        except ValueError as ve:
            messagebox.showerror("Input Error", str(ve))
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
            print(f"Error in start_solver: {e}")  # Для дебагу

    def next_step(self):
        if self.current_step < len(self.states) - 1:
            self.current_step += 1
            self.show_state(self.states[self.current_step])
            self.btn_prev.config(state=tk.NORMAL if self.current_step > 0 else tk.DISABLED)
            if self.current_step == len(self.states) - 1:
                self.btn_next.config(state=tk.DISABLED)
                self.btn_end.config(state=tk.DISABLED)
                if self.solver:
                    self.show_stats()

    def prev_step(self):
        if self.current_step > 0:
            self.current_step -= 1
            self.show_state(self.states[self.current_step])
            self.btn_next.config(state=tk.NORMAL)
            self.btn_end.config(state=tk.NORMAL)
            if self.current_step == 0:
                self.btn_prev.config(state=tk.DISABLED)

    def go_to_end(self):
        while self.current_step < len(self.states) - 1:
            self.next_step()

    def show_stats(self):
        if not self.solver:
            self.text_log.insert(tk.END, "No solver initialized.\n")
            return
        stats = self.solver.get_stats()
        stat_log = "\nStatistics:\n"
        stat_log += f"Iterations: {stats['iterations']}\n"
        stat_log += f"Dead Ends: {stats['dead_ends']}\n"
        stat_log += f"Generated States: {stats['generated_states']}\n"
        stat_log += f"Max Memory (MB): {stats['max_memory_mb']:.2f}\n"
        if 'restarts_used' in stats:
            stat_log += f"Restarts Used: {stats['restarts_used']}\n"
        stat_log += f"Solution Cost: {stats['solution_cost']:.2f}\n"
        self.text_log.insert(tk.END, stat_log)

    def show_state(self, state):
        log = ""
        title = "TSP State"
        candidates = None
        if state['type'] == 'state':
            log = f"Pos {state['pos']}, curr {state['curr']}, cost {state['cost']}, candidates {state['candidates']}\n"
            self.current_path = state['path']
            candidates = state['candidates']
            title = "Backtracking: Considering candidates"
        elif state['type'] == 'try':
            log = f"Trying vertex {state['next']}, new cost {state['new_cost']}\n"
            self.current_path = state['path']
            title = "Backtracking: Trying next vertex"
        elif state['type'] == 'backtrack':
            log = f"Backtracking from vertex {state['from']}\n"
            self.current_path = state['path']
            title = "Backtracking: Reverting"
        elif state['type'] == 'solution_found':
            log = f"Solution found! Cost: {state['cost']}\n"
            self.current_path = state['path']
            title = "Solution Found"
        elif state['type'] == 'dead_end':
            log = f"Dead end, total cost {state['cost']}\n"
            title = "Dead End"
        elif state['type'] == 'restart':
            log = f"Restart {state['num']}, start vertex {state['start']}\n"
            title = "Hill Climbing: Restart"
        elif state['type'] == 'initial_path':
            log = f"Initial path cost: {state['cost']}\n"
            self.current_path = state['path']
            title = "Hill Climbing: Initial Path"
        elif state['type'] == 'neighbors_generated':
            log = f"Generated {state['num']} neighbors\n"
            title = "Hill Climbing: Neighbors Generated"
        elif state['type'] == 'better_neighbor':
            log = f"Better neighbor found, cost {state['cost']}\n"
            self.current_path = state['neigh']
            title = "Hill Climbing: Better Neighbor"
        elif state['type'] == 'sideways_move':
            log = f"Sideways move, count {state['sideways_count']}\n"
            self.current_path = state['neigh']
            title = "Hill Climbing: Sideways Move"
        elif state['type'] == 'update_path':
            log = f"Updated path cost: {state['cost']}\n"
            self.current_path = state['path']
            title = "Hill Climbing: Updated Path"
        elif state['type'] == 'local_optimum':
            log = f"Local optimum reached, cost {state['cost']}\n"
            self.current_path = state['path']
            title = "Hill Climbing: Local Optimum"
        elif state['type'] == 'final_solution':
            log = f"Final solution, cost {state['cost']}\n"
            self.current_path = state['path']
            title = "Final Solution"
        elif state['type'] == 'done':
            log = "Execution completed\n"
        
        self.text_log.insert(tk.END, log)
        self.text_log.see(tk.END)
        
        plot_tsp_state(self.fig, self.ax, self.graph, self.current_path, candidates, title, show_weights=True)

if __name__ == "__main__":
    root = tk.Tk()
    app = TSPApp(root)
    root.mainloop()