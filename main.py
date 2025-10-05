# main.py
from graph import Graph
from tsp_backtracking import TSPBacktracking
from tsp_hill_climbing import TSPHillClimbing
from heuristics import no_heuristic, nearest_neighbor_heuristic, cheapest_insertion_heuristic
from visualization import visualize_tsp_solution, visualize_comparison, visualize_graph_statistics
import pandas as pd
import random
import time
import matplotlib.pyplot as plt
import numpy as np

def run_experiments(n_experiments=20, n_vertices=100, max_path_length=2000, visualize_small_n=False):
    """Проведення серії експериментів для порівняння алгоритмів та евристик."""
    print(f"Експерименти TSP: n={n_vertices}, max_path={max_path_length}")
    print("-" * 80)
    
    graph = Graph(n_vertices, seed=42)
    random.seed(42)
    initial_states = [random.randint(0, n_vertices - 1) for _ in range(n_experiments)]
    
    print(f"Початкові вершини: {initial_states}")
    
    # Алгоритми: AS IS, з N1, з власною, Hill Climbing
    algorithms = [
        {'name': 'АНП (AS IS)', 'type': 'backtracking', 'heuristic': no_heuristic},
        {'name': 'АНП (N1)', 'type': 'backtracking', 'heuristic': nearest_neighbor_heuristic},
        {'name': 'АНП (Власна)', 'type': 'backtracking', 'heuristic': cheapest_insertion_heuristic},
        {'name': 'АЛП (Hill Climbing)', 'type': 'hill_climbing', 'heuristic': None}
    ]
    
    all_results = []
    
    # Зберігаємо розв'язки для візуалізації, якщо n мале
    solutions_for_viz = {}
    
    for algo in algorithms:
        print(f"\n{algo['name']}")
        print("-" * 60)
        
        results = []
        for exp_num in range(n_experiments):
            start_v = initial_states[exp_num]
            print(f"  Експ {exp_num+1}/{n_experiments} (start={start_v})... ", end='', flush=True)
            
            if algo['type'] == 'backtracking':
                solver = TSPBacktracking(graph, max_path_length, heuristic=algo['heuristic'], log_intermediates=True)
            else:
                solver = TSPHillClimbing(graph, max_path_length)
            
            start_time = time.time()
            solution = solver.solve(start_v)
            elapsed = time.time() - start_time
            
            print(f"{'Знайдено' if solution else 'Не знайдено'} за {elapsed:.1f}с")
            
            stats = solver.get_stats()
            cost = sum(graph.get_weight(solution[i], solution[i+1]) for i in range(len(solution)-1)) if solution else None
            
            # Зберігаємо перший розв'язок для візуалізації
            if visualize_small_n and exp_num == 0:
                solutions_for_viz[algo['name']] = solution
            
            heuristic_name = 'AS IS' if '(AS IS)' in algo['name'] else 'N1' if '(N1)' in algo['name'] else 'Власна' if 'Власна' in algo['name'] else 'N/A'
            # visualize_tsp_s(graph, solver, filename="process.gif")
            result = {
                'Algorithm': algo['name'],
                'Heuristic': heuristic_name,
                'Exp': exp_num + 1,
                'Start': start_v,
                'Found': 'Так' if solution else 'Ні',
                'Cost': round(cost, 2) if cost else '-',
                'Iterations': stats['iterations'],
                'Dead_Ends': stats['dead_ends'],
                'States': stats['generated_states'],
                'Memory_MB': stats['max_memory_mb'],
                'Time_s': round(elapsed, 2)
            }
            results.append(result)
            all_results.append(result)
        
        df = pd.DataFrame(results)
        print("\nТаблиця результатів:")
        print(df.to_string(index=False))
        
        found = df[df['Found'] == 'Так']
        print(f"\nПідсумок:")
        print(f"  Знайдено: {len(found)}/{n_experiments} ({100*len(found)/n_experiments:.1f}%)")
        if len(found) > 0:
            costs = pd.to_numeric(found['Cost'], errors='coerce')
            print(f"  Середня вартість: {costs.mean():.2f}")
            print(f"  Мін вартість: {costs.min():.2f}")
        print(f"  Середні ітерації: {df['Iterations'].mean():.0f}")
        print(f"  Середні глухі кути: {df['Dead_Ends'].mean():.0f}")
        print(f"  Середні стани: {df['States'].mean():.0f}")
        print(f"  Середня пам'ять: {df['Memory_MB'].mean():.2f} МБ")
        print(f"  Середній час: {df['Time_s'].mean():.2f} с")
    
    # Загальне порівняння
    print(f"\n{'=' * 80}")
    print("ПІДСУМОК ПОРІВНЯННЯ")
    print(f"{'=' * 80}")
    df_all = pd.DataFrame(all_results)
    for algo in df_all['Algorithm'].unique():
        algo_data = df_all[df_all['Algorithm'] == algo]
        found_count = len(algo_data[algo_data['Found'] == 'Так'])
        costs = pd.to_numeric(algo_data[algo_data['Cost'] != '-']['Cost'], errors='coerce')
        print(f"{algo}:")
        print(f"  Успішність: {found_count}/{n_experiments} ({100*found_count/n_experiments:.1f}%)")
        if len(costs.dropna()) > 0:
            print(f"  Середня вартість: {costs.mean():.2f}")
        print(f"  Середні ітерації: {algo_data['Iterations'].mean():.0f}")
        print(f"  Середні стани: {algo_data['States'].mean():.0f}")
        print(f"  Середній час: {algo_data['Time_s'].mean():.2f}с")
        print()
    
    # Збереження
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    df_all.to_csv(f'results_{timestamp}.csv', index=False)
    print(f"Результати збережено: results_{timestamp}.csv")
    
    # Візуалізація тільки для малого n
    if visualize_small_n:
        print("\nСтворення візуалізацій графа...")
        visualize_graph_statistics(graph, "graph_stats.png")
        for algo_name, sol in solutions_for_viz.items():
            visualize_tsp_solution(graph, sol, f"{algo_name} Solution", f"{algo_name.lower().replace(' ', '_')}_solution.png")
        # Порівняння
        sols = [solutions_for_viz.get(name, None) for name in ['АНП (AS IS)', 'АНП (N1)', 'АНП (Власна)', 'АЛП (Hill Climbing)']]
        visualize_comparison(graph, *sols, filename="comparison_solutions.png")
        print("Візуалізації збережено як PNG файли!")
    
    return df_all

if __name__ == "__main__":
    # Для великих n - без візуалізації
    run_experiments(n_experiments=20, n_vertices=100, max_path_length=2000, visualize_small_n=False)
    
    # Для тесту з візуалізацією - запусти окремо з малим n
    run_experiments(n_experiments=5, n_vertices=10, max_path_length=200, visualize_small_n=True)