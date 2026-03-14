"""TSP Solver GUI application.

Run this module directly to launch the Tkinter interface::

    python app.py

The GUI lets you configure algorithm parameters, step through the solver's
decision-making process one event at a time, and inspect statistics upon
completion.
"""

import numpy as np
import random
from typing import List, Callable
import time
import sys
import psutil
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

from graph import Graph
from heuristics import n1_heuristic, custom_heuristic
from backtracking import TSPBacktracking
from hill_climbing import TSPHillClimbing
from visualization import plot_tsp_state

sys.setrecursionlimit(10000)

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
        algos = ["ANP N1 (given heuristic)", "ANP Custom (own heuristic)", "ALP Hill Climbing"]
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
            self.solver = None
            self.text_log.delete(1.0, tk.END)
            self.text_log.insert(tk.END, f"Starting {algo_name} from vertex {self.start}\n")
            self.text_log.insert(tk.END, "Note: Edge weights are visible (gray: all edges, red: path edges).\n")
            self.text_log.insert(tk.END, "Path cost is the sum of weights along the red path edges.\n\n")
            
            heuristic_map = {
                "ANP N1 (given heuristic)": n1_heuristic,
                "ANP Custom (own heuristic)": custom_heuristic
            }
            
            if algo_name in heuristic_map:
                self.solver = TSPBacktracking(self.graph, heuristic_map[algo_name], max_path, time_limit, mem_limit)
                gen = self.solver.solve_generator(self.start)
            elif algo_name == "ALP Hill Climbing":
                self.solver = TSPHillClimbing(self.graph, max_path, time_limit=time_limit, mem_limit=mem_limit)
                gen = self.solver.solve_generator(self.start)
            else:
                raise ValueError("Invalid algorithm selected")
            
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
            print(f"Error in start_solver: {e}")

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