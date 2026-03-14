"""Heuristic ordering functions for the TSP backtracking solver.

Each heuristic receives the current search state and returns *candidates*
reordered by estimated promise — lower priority first.
"""

from typing import List
import numpy as np


def n1_heuristic(graph, curr: int, candidates: List[int], visited: List[bool], cost: float, max_cost: float) -> List[int]:
    """N1 (nearest-neighbor) heuristic: sort candidates by direct edge cost."""
    return sorted(candidates, key=lambda v: graph.get_weight(curr, v))


def custom_heuristic(graph, curr: int, candidates: List[int], visited: List[bool], cost: float, max_cost: float) -> List[int]:
    """Lookahead heuristic: rank candidates by edge cost plus average distance to remaining vertices.

    Priority = edge_cost + 0.5 * avg_distance_to_unvisited.
    Candidates whose addition would already exceed *max_cost* are pushed to the end.
    """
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