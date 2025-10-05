# heuristics.py
from typing import List

def nearest_neighbor_heuristic(graph, current_vertex: int, candidates: List[int], 
                               visited: List[bool], current_cost: float, max_cost: float) -> List[int]:
    """
    N1 - Евристика найближчого сусіда.
    Сортує кандидатів за відстанню від поточної вершини (від найближчої до найдальшої).
    """
    if not candidates:
        return candidates
    
    # Сортуємо кандидатів за відстанню від current_vertex
    sorted_candidates = sorted(candidates, 
                              key=lambda v: graph.get_weight(current_vertex, v))
    return sorted_candidates


def cheapest_insertion_heuristic(graph, current_vertex: int, candidates: List[int],
                                 visited: List[bool], current_cost: float, max_cost: float) -> List[int]:
    """
    Власна евристика: Cheapest Insertion.
    Вибирає вершину, яка найменше збільшить вартість поточного шляху.
    Враховує не тільки відстань від поточної вершини, але й можливу вартість повернення.
    """
    if not candidates:
        return candidates
    
    n = graph.n_vertices
    remaining_vertices = len(candidates)
    
    # Оцінюємо для кожного кандидата
    evaluations = []
    for vertex in candidates:
        edge_cost = graph.get_weight(current_vertex, vertex)
        
        # Оцінюємо приблизну вартість до кінця:
        # 1. Вартість до цієї вершини
        # 2. Середня вартість ребра * залишок вершин
        # 3. Мінімальна вартість повернення до старту (з будь-якої невідвіданої)
        
        avg_edge = 20  # Середнє значення ваги (10-30)
        estimated_remaining = avg_edge * (remaining_vertices - 1)
        
        # Знаходимо мінімальну вартість повернення
        min_return_cost = min(graph.get_weight(v, 0) for v in candidates)
        
        total_estimate = current_cost + edge_cost + estimated_remaining + min_return_cost
        
        # Якщо оцінка перевищує ліміт, даємо нижчий пріоритет
        if total_estimate > max_cost:
            priority = float('inf')
        else:
            # Пріоритет: вартість ребра + фактор "близькості до початку"
            return_estimate = graph.get_weight(vertex, 0)
            priority = edge_cost + 0.1 * return_estimate
        
        evaluations.append((priority, vertex))
    
    # Сортуємо за пріоритетом
    evaluations.sort()
    return [v for _, v in evaluations]


def lookahead_heuristic(graph, current_vertex: int, candidates: List[int],
                       visited: List[bool], current_cost: float, max_cost: float) -> List[int]:
    """
    Власна евристика: Two-Step Lookahead.
    Оцінює не тільки наступний крок, але й крок після нього.
    """
    if not candidates:
        return candidates
    
    evaluations = []
    for vertex in candidates:
        edge_cost = graph.get_weight(current_vertex, vertex)
        
        # Дивимось на наступний можливий крок
        next_candidates = [v for v in candidates if v != vertex]
        if next_candidates:
            # Мінімальна вартість наступного кроку
            min_next_cost = min(graph.get_weight(vertex, v) for v in next_candidates)
            total_cost = edge_cost + 0.5 * min_next_cost
        else:
            # Якщо це остання вершина, дивимось на повернення
            total_cost = edge_cost + graph.get_weight(vertex, 0)
        
        evaluations.append((total_cost, vertex))
    
    evaluations.sort()
    return [v for _, v in evaluations]


def no_heuristic(graph, current_vertex: int, candidates: List[int],
                visited: List[bool], current_cost: float, max_cost: float) -> List[int]:
    """
    Без евристики - повертає кандидатів у початковому порядку.
    Це реалізація "AS IS" для АНП.
    """
    return candidates