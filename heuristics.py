# heuristics.py
from typing import List

def nearest_neighbor_heuristic(graph, current_vertex: int, candidates: List[int], 
                               visited: List[bool], current_cost: float, max_cost: float) -> List[int]:
    """N1: Евристика найближчого сусіда. Сортує кандидатів за відстанню від поточної вершини."""
    return sorted(candidates, key=lambda v: graph.get_weight(current_vertex, v))

def cheapest_insertion_heuristic(graph, current_vertex: int, candidates: List[int],
                                 visited: List[bool], current_cost: float, max_cost: float) -> List[int]:
    """Власна евристика: Cheapest Insertion. Пріоритизує вставку з мінімальним збільшенням вартості."""
    if not candidates:
        return candidates
    n = graph.n_vertices
    remaining = len(candidates)
    avg_edge = 20
    evaluations = []
    for vertex in candidates:
        edge_cost = graph.get_weight(current_vertex, vertex)
        estimated_remaining = avg_edge * (remaining - 1)
        min_return = min(graph.get_weight(v, 0) for v in candidates)
        total_estimate = current_cost + edge_cost + estimated_remaining + min_return
        priority = float('inf') if total_estimate > max_cost else edge_cost + 0.1 * graph.get_weight(vertex, 0)
        evaluations.append((priority, vertex))
    evaluations.sort()
    return [v for _, v in evaluations]

def no_heuristic(graph, current_vertex: int, candidates: List[int],
                 visited: List[bool], current_cost: float, max_cost: float) -> List[int]:
    """Без евристики: повертає кандидатів у початковому порядку (AS IS)."""
    return candidates