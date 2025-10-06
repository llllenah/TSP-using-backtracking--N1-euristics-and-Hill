from typing import List, Callable
import numpy as np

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