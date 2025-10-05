# visualization.py
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from matplotlib.animation import FuncAnimation
import os

def visualize_tsp_process(graph, solver, start_vertex=0, filename="tsp_process.gif", interval=500, save_frames=False):
    """
    Візуалізує процес пошуку шляху TSP крок за кроком (анімація).
    Для backtracking: показує рекурсивне розширення шляху.
    Для hill climbing: показує покращення шляху.
    Зберігає як GIF або окремі PNG фрейми.
    """
    n = graph.n_vertices
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {i: (np.cos(angle), np.sin(angle)) for i, angle in enumerate(angles)}
    
    # Фон: всі ребра (один раз)
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    for i in range(n):
        for j in range(i + 1, n):
            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            ax.plot(x, y, 'lightgray', linewidth=0.3, alpha=0.3, zorder=1)
    
    # Початковий стан
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Легенда
    legend_elements = [
        Line2D([0], [0], color='red', lw=2, label='Поточний шлях'),
        Line2D([0], [0], color='lightgray', lw=1, label='Всі ребра'),
        plt.scatter([], [], s=300, c='lightgreen', edgecolors='darkgreen', lw=2, label='Старт'),
        plt.scatter([], [], s=200, c='yellow', edgecolors='orange', lw=1.5, label='Відвідані'),
        plt.scatter([], [], s=100, c='lightgray', edgecolors='gray', lw=1, label='Невідвідані')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    # Збираємо проміжні стани (потрібно реалізувати в solver)
    intermediate_paths = solver.get_intermediate_paths() if hasattr(solver, 'get_intermediate_paths') else []
    if not intermediate_paths:
        # Якщо немає логів, симулюємо для демонстрації (заміни на реальні)
        print("Попередження: Логуйте проміжні шляхи в solver для повної анімації.")
        intermediate_paths = [[]]  # Порожній для старту
    
    def animate(frame):
        ax.clear()
        # Фон знову
        for i in range(n):
            for j in range(i + 1, n):
                x = [pos[i][0], pos[j][0]]
                y = [pos[i][1], pos[j][1]]
                ax.plot(x, y, 'lightgray', linewidth=0.3, alpha=0.3, zorder=1)
        
        current_path = intermediate_paths[frame % len(intermediate_paths)] if intermediate_paths else []
        current_cost = sum(graph.get_weight(current_path[i], current_path[i+1]) for i in range(len(current_path)-1)) if len(current_path) > 1 else 0
        
        # Малюємо поточний шлях
        if len(current_path) > 1:
            for idx in range(len(current_path) - 1):
                i, j = current_path[idx], current_path[idx + 1]
                x = [pos[i][0], pos[j][0]]
                y = [pos[i][1], pos[j][1]]
                ax.plot(x, y, 'red', linewidth=2, alpha=0.7, zorder=3)
                # Стрілка
                ax.annotate('', xy=(x[1], y[1]), xytext=(x[0], y[0]),
                            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.7), zorder=3)
        
        # Вершини
        visited_set = set(current_path)
        for i in range(n):
            x, y = pos[i]
            if i == start_vertex:
                ax.scatter(x, y, s=300, c='lightgreen', edgecolors='darkgreen', linewidths=2, zorder=5)
                ax.text(x, y, str(i), fontsize=10, ha='center', va='center', fontweight='bold', zorder=6)
            elif i in visited_set:
                ax.scatter(x, y, s=200, c='yellow', edgecolors='orange', linewidths=1.5, zorder=4)
                ax.text(x, y, str(i), fontsize=8, ha='center', va='center', zorder=6)
            else:
                ax.scatter(x, y, s=100, c='lightgray', edgecolors='gray', linewidths=1, zorder=2)
                ax.text(x, y, str(i), fontsize=6, ha='center', va='center', zorder=6)
        
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f"Процес TSP: Крок {frame+1} | Вартість: {current_cost:.2f} | Шлях: {current_path}", 
                     fontsize=14, fontweight='bold', pad=20)
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        return()
    
    if len(intermediate_paths) == 0:
        # Якщо немає даних, покажи статичний граф
        plt.title("Граф TSP (без проміжних станів)")
        if filename:
            plt.savefig(filename.replace('.gif', '.png'), dpi=150, bbox_inches='tight')
            print(f"Статичний граф збережено: {filename.replace('.gif', '.png')}")
        else:
            plt.show()
        plt.close()
        return
    
    # Анімація
    anim = FuncAnimation(fig, animate, frames=len(intermediate_paths), interval=interval, repeat=True)
    
    if filename.endswith('.gif'):
        anim.save(filename, writer='pillow', fps=int(1000/interval))
        print(f"Анімація збережено: {filename}")
    else:
        # Збережи фрейми як PNG
        os.makedirs('frames', exist_ok=True)
        for frame in range(len(intermediate_paths)):
            animate(frame)
            frame_file = f"frames/frame_{frame:03d}.png"
            plt.savefig(frame_file, dpi=150, bbox_inches='tight')
        print(f"Фрейми збережено в папку 'frames/'")
    
    plt.close()

def visualize_tsp_solution(graph, solution, title="TSP Solution", filename=None):
    """Статична візуалізація фінального шляху TSP."""
    n = graph.n_vertices
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {i: (np.cos(angle), np.sin(angle)) for i, angle in enumerate(angles)}
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    
    # Фон: всі ребра
    for i in range(n):
        for j in range(i + 1, n):
            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            ax.plot(x, y, 'lightgray', linewidth=0.3, alpha=0.3, zorder=1)
    
    # Шлях
    cost = 0
    if solution:
        for idx in range(len(solution) - 1):
            i, j = solution[idx], solution[idx + 1]
            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            w = graph.get_weight(i, j)
            cost += w
            ax.annotate('', xy=(x[1], y[1]), xytext=(x[0], y[0]),
                        arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.7), zorder=3)
        title_text = f"{title}\nВартість: {cost:.2f} | Вершин: {n}"
    else:
        title_text = f"{title}\nБез розв'язку | Вершин: {n}"
    
    # Вершини
    for i in range(n):
        x, y = pos[i]
        if solution and i == solution[0]:
            ax.scatter(x, y, s=300, c='lightgreen', edgecolors='darkgreen', linewidths=2, zorder=5)
            ax.text(x, y, str(i), fontsize=10, ha='center', va='center', fontweight='bold', zorder=6)
        elif solution and i in solution[:-1]:
            ax.scatter(x, y, s=200, c='yellow', edgecolors='orange', linewidths=1.5, zorder=4)
            ax.text(x, y, str(i), fontsize=8, ha='center', va='center', zorder=6)
        else:
            ax.scatter(x, y, s=100, c='lightgray', edgecolors='gray', linewidths=1, zorder=2)
            ax.text(x, y, str(i), fontsize=6, ha='center', va='center', zorder=6)
    
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title_text, fontsize=14, fontweight='bold', pad=20)
    
    legend_elements = [
        Line2D([0], [0], color='red', lw=2, label='Шлях TSP'),
        Line2D([0], [0], color='lightgray', lw=1, label='Всі ребра'),
        plt.scatter([], [], s=300, c='lightgreen', edgecolors='darkgreen', lw=2, label='Старт'),
        plt.scatter([], [], s=200, c='yellow', edgecolors='orange', lw=1.5, label='Відвідані')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Збережено: {filename}")
    else:
        plt.show()
    plt.close()
    return cost

def visualize_comparison(graph, as_is_solution, n1_solution, custom_solution, hill_solution, filename="comparison.png"):
    """Порівняння фінальних розв'язків (статичне)."""
    n = graph.n_vertices
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {i: (np.cos(angle), np.sin(angle)) for i, angle in enumerate(angles)}
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 20))
    titles = ["АНП (AS IS)", "АНП (N1)", "АНП (Власна)", "АЛП (Hill)"]
    solutions = [as_is_solution, n1_solution, custom_solution, hill_solution]
    
    for idx, (ax, title, sol) in enumerate(zip(axes.flat, titles, solutions)):
        _draw_single_solution(graph, sol, pos, ax, title)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Порівняння збережено: {filename}")
    plt.close()

def _draw_single_solution(graph, solution, pos, ax, title):
    n = graph.n_vertices
    # Фон
    for i in range(n):
        for j in range(i + 1, n):
            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            ax.plot(x, y, 'lightgray', linewidth=0.2, alpha=0.2, zorder=1)
    
    cost = 0
    if solution:
        for idx in range(len(solution) - 1):
            i, j = solution[idx], solution[idx + 1]
            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            w = graph.get_weight(i, j)
            cost += w
            ax.annotate('', xy=(x[1], y[1]), xytext=(x[0], y[0]),
                        arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.7), zorder=3)
        title_text = f"{title}\nВартість: {cost:.2f}"
    else:
        title_text = f"{title}\nБез розв'язку"
    
    # Вершини
    for i in range(n):
        x, y = pos[i]
        if solution and i == solution[0]:
            ax.scatter(x, y, s=200, c='lightgreen', edgecolors='darkgreen', linewidths=2, zorder=5)
        elif solution and i in solution[:-1]:
            ax.scatter(x, y, s=150, c='yellow', edgecolors='orange', linewidths=1, zorder=4)
        else:
            ax.scatter(x, y, s=80, c='lightgray', edgecolors='gray', linewidths=0.5, zorder=2)
    
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title_text, fontsize=12, fontweight='bold')

def visualize_graph_statistics(graph, filename="graph_stats.png"):
    """Статистика графа: розподіл ваг (якщо потрібно)."""
    n = graph.n_vertices
    weights = [graph.get_weight(i, j) for i in range(n) for j in range(i + 1, n)]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Гістограма
    ax1 = axes[0]
    ax1.hist(weights, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Вага ребра')
    ax1.set_ylabel('Частота')
    ax1.set_title(f'Розподіл ваг (n={n})')
    ax1.grid(axis='y', alpha=0.3)
    ax1.axvline(np.mean(weights), color='red', linestyle='--', lw=2, label=f'Середнє: {np.mean(weights):.2f}')
    ax1.legend()
    
    # Boxplot
    ax2 = axes[1]
    ax2.boxplot(weights, vert=True, patch_artist=True, boxprops=dict(facecolor='lightblue'),
                medianprops=dict(color='red', lw=2))
    ax2.set_ylabel('Вага ребра')
    ax2.set_title('Статистика')
    ax2.grid(axis='y', alpha=0.3)
    
    stats_text = f"Мін: {min(weights):.0f}\nМакс: {max(weights):.0f}\nСереднє: {np.mean(weights):.2f}\nМедіана: {np.median(weights):.2f}\nСтд: {np.std(weights):.2f}"
    ax2.text(1.3, np.median(weights), stats_text, fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Статистика збережено: {filename}")
    plt.close()

if __name__ == "__main__":
    from graph import Graph
    from tsp_backtracking import TSPBacktracking
    from tsp_hill_climbing import TSPHillClimbing
    from heuristics import no_heuristic, nearest_neighbor_heuristic, cheapest_insertion_heuristic
    
    print("Тестування візуалізації процесу...")
    graph = Graph(10, seed=42)
    # Припустимо, solver має get_intermediate_paths() - додай логування в solver
    solver = TSPBacktracking(graph, 200, heuristic=no_heuristic)
    solution = solver.solve(0)
    
    visualize_tsp_process(graph, solver, filename="backtracking_process.gif")
    print("Тест завершено!")