# TSP Solver: Backtracking with Heuristics and Hill Climbing

An interactive, step-by-step visualizer for solving the **Traveling Salesman Problem (TSP)** using three algorithms:

- **ANP N1** — Backtracking with a nearest-neighbor heuristic
- **ANP Custom** — Backtracking with a lookahead heuristic
- **ALP Hill Climbing** — Local search with 2-opt moves, sideways moves, and random restarts

Built with Python, Tkinter, and Matplotlib.

---

## Features

- Step-by-step visualization with **Previous / Next / Go to End** controls
- Circular graph layout with colored vertices and weighted edges
- Real-time log of algorithm decisions (backtracking steps, restarts, local optima)
- Performance statistics: iterations, dead ends, memory usage, solution cost
- Configurable parameters: number of vertices, max path length, time limit, memory limit

---

## Algorithms

### Backtracking (ANP)

Depth-first search over all Hamiltonian cycle permutations with cost-bound pruning.

Two heuristics control the order in which candidates are explored:

| Heuristic | Strategy |
|-----------|----------|
| **N1** (nearest neighbor) | Sorts candidates by the direct edge weight from the current vertex |
| **Custom** (lookahead) | Ranks candidates by `edge_cost + 0.5 × avg_distance_to_remaining_vertices`, skipping over-budget branches |

Both heuristics preserve completeness — they affect traversal order, not correctness.

### Hill Climbing (ALP)

Local search initialized with a greedy nearest-neighbor tour, then improved by **2-opt swaps**.

- **Sideways moves** — accepts equal-cost neighbors to escape plateaus (up to 100 per iteration)
- **Random restarts** — reruns from a different start vertex when a local optimum is reached (up to 10 restarts)
- **Early termination** — stops when solution cost drops below 95% of the max path length

For graphs with ≤ 20 vertices all possible 2-opt swaps are evaluated; for larger graphs up to 200 random swap pairs are sampled.

---

## Project Structure

```
.
├── app.py            # Tkinter GUI application (entry point)
├── graph.py          # Graph class with random weighted adjacency matrix
├── backtracking.py   # TSPBacktracking solver (generator-based)
├── heuristics.py     # n1_heuristic and custom_heuristic functions
├── hill_climbing.py  # TSPHillClimbing solver (generator-based)
└── visualization.py  # Matplotlib circular graph renderer
```

---

## Requirements

- Python 3.8+
- See [requirements.txt](requirements.txt) for dependencies

---

## Setup

```bash
# Clone the repository
git clone <repo-url>
cd TSP-using-backtracking--N1-euristics-and-Hill

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

> **Note:** Tkinter is included with most Python distributions. If it is missing, install it via your system package manager (e.g., `sudo apt install python3-tk` on Debian/Ubuntu).

---

## Usage

```bash
python app.py
```

1. Set the number of vertices, max path length, time limit, and memory limit.
2. Choose an algorithm from the dropdown.
3. Click **Start / Restart** to run the solver.
4. Step through the execution with **Previous Step** and **Next Step**.
5. Click **Go to End** to skip to the final result and see statistics.

---

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| N vertices | 10 | Number of cities (graph nodes) |
| Max path length | 2000 | Upper bound on valid tour cost |
| Time limit | 1800 s | Wall-clock timeout per run |
| Memory limit | 1024 MB | RSS memory cap |

Edge weights are integers drawn uniformly from [10, 30]. The graph is generated with a fixed seed (42) for reproducibility.

---

## Algorithm Comparison

| Property | Backtracking N1 | Backtracking Custom | Hill Climbing |
|----------|----------------|---------------------|---------------|
| Complete | Yes | Yes | No |
| Optimal | First valid only | First valid only | Local optimum |
| Heuristic | Greedy edge cost | Lookahead projection | 2-opt neighborhood |
| Restarts | — | — | Up to 10 |
| Best for | Small graphs | Small graphs | Larger graphs |

---

## License

[MIT](LICENSE)
