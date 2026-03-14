"""Matplotlib-based circular graph renderer for TSP state visualization."""

import numpy as np
import matplotlib.pyplot as plt


def plot_tsp_state(fig, ax, graph, path, candidates=None, title="TSP State", show_weights=True):
    """Draw the current TSP state on *ax* using a circular vertex layout.

    Vertex colors:
    - **Green** — start vertex of the current path
    - **Yellow** — vertices already in the path
    - **Light gray** — unvisited vertices
    - **Blue** (semi-transparent) — candidate vertices being considered

    Edge colors:
    - **Light gray** — all edges (background)
    - **Red** — edges in the current path (with weight labels)

    Args:
        fig: Matplotlib figure (used to trigger a canvas redraw).
        ax: Matplotlib axes to draw on (cleared before drawing).
        graph: :class:`~graph.Graph` instance providing vertex count and edge weights.
        path: Ordered list of vertex indices representing the current partial or complete tour.
        candidates: Optional list of vertex indices to highlight as candidates.
        title: Title displayed above the plot.
        show_weights: If ``True``, draw weight labels on background edges.
    """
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