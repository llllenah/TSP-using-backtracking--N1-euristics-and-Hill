# visualization.py
from typing import List, Dict
import networkx as nx

class SearchTreeVisualizer:
    def __init__(self, tree_nodes: List[Dict]):
        self.tree_nodes = tree_nodes
        self.G = nx.DiGraph()

    def build_tree(self):
        """Будуємо дерево пошуку з логованих вузлів."""
        if not self.tree_nodes:
            return
        
        # Додаємо вузли
        for node in self.tree_nodes:
            node_id = node['id']
            vertex = node['vertex']
            cost = node['cost']
            action = node['action']
            
            label = f"v{vertex}\nc={cost:.0f}"
            if action == 'backtrack':
                label += "\n[BT]"
            
            self.G.add_node(node_id, 
                          label=label,
                          vertex=vertex,
                          cost=cost,
                          is_backtrack=(action == 'backtrack'))
        
        # Додаємо ребра
        for node in self.tree_nodes:
            if node['parent'] is not None:
                # Знаходимо ID батьківського вузла
                parent_nodes = [n for n in self.tree_nodes 
                              if n['vertex'] == node['parent'] 
                              and n['timestamp'] < node['timestamp']]
                if parent_nodes:
                    parent_id = parent_nodes[-1]['id']
                    self.G.add_edge(parent_id, node['id'])

    def render_dot(self) -> str:
        """Генеруємо DOT код для Graphviz."""
        self.build_tree()
        
        if not self.G.nodes:
            return "digraph { label=\"Empty tree\" }"
        
        dot = 'digraph SearchTree {\n'
        dot += '  rankdir=TB;\n'
        dot += '  node [shape=box, fontsize=10];\n'
        dot += '  edge [arrowsize=0.7];\n'
        dot += '  graph [nodesep=0.5, ranksep=0.8];\n\n'
        
        # Групуємо вузли за глибиною для кращого лейауту
        depths = {}
        for node_id in self.G.nodes:
            node_data = next(n for n in self.tree_nodes if n['id'] == node_id)
            depth = node_data['depth']
            if depth not in depths:
                depths[depth] = []
            depths[depth].append(node_id)
        
        # Додаємо вузли з кольорами
        for node_id, data in self.G.nodes(data=True):
            label = data.get('label', str(node_id))
            is_bt = data.get('is_backtrack', False)
            
            style = 'filled'
            fillcolor = 'lightcoral' if is_bt else 'lightblue'
            
            dot += f'  {node_id} [label="{label}", style="{style}", fillcolor="{fillcolor}"];\n'
        
        dot += '\n'
        
        # Додаємо rank constraints для вирівнювання по рівнях
        for depth, nodes in depths.items():
            if len(nodes) > 1:
                dot += f'  {{ rank=same; {" ".join(map(str, nodes))} }}\n'
        
        dot += '\n'
        
        # Додаємо ребра
        for u, v in self.G.edges():
            dot += f'  {u} -> {v};\n'
        
        dot += '}\n'
        return dot

    def render_ascii(self, max_depth: int = 5) -> str:
        """ASCII представлення дерева (обмежена глибина)."""
        self.build_tree()
        
        if not self.G.nodes:
            return "Empty tree"
        
        if len(self.tree_nodes) > 100:
            return f"Tree too large ({len(self.tree_nodes)} nodes). Use DOT visualization."
        
        # Знаходимо корінь (вузол без батьків)
        roots = [n for n in self.G.nodes() if self.G.in_degree(n) == 0]
        if not roots:
            return "No root found"
        
        root = roots[0]
        
        def print_subtree(node_id: int, prefix: str = "", depth: int = 0) -> List[str]:
            if depth > max_depth:
                return [prefix + "..."]
            
            node_data = next(n for n in self.tree_nodes if n['id'] == node_id)
            vertex = node_data['vertex']
            cost = node_data['cost']
            is_bt = node_data['action'] == 'backtrack'
            
            lines = []
            marker = "[BT]" if is_bt else ""
            lines.append(f"{prefix}v{vertex} (c={cost:.0f}) {marker}")
            
            children = list(self.G.successors(node_id))
            for i, child in enumerate(children):
                is_last = (i == len(children) - 1)
                child_prefix = prefix + ("└── " if is_last else "├── ")
                continuation = prefix + ("    " if is_last else "│   ")
                
                child_lines = print_subtree(child, continuation, depth + 1)
                lines.append(child_prefix + child_lines[0].strip())
                lines.extend(child_lines[1:])
            
            return lines
        
        tree_str = "\n".join(print_subtree(root))
        
        if max_depth < 10:
            tree_str += f"\n\n(Showing depth up to {max_depth})"
        
        return tree_str

    def get_statistics(self) -> Dict:
        """Отримуємо статистику дерева."""
        self.build_tree()
        
        total_nodes = len(self.tree_nodes)
        expansions = sum(1 for n in self.tree_nodes if n['action'] == 'expand')
        backtracks = sum(1 for n in self.tree_nodes if n['action'] == 'backtrack')
        
        if self.G.nodes:
            max_depth = max(n['depth'] for n in self.tree_nodes)
            # Виправлення: викликаємо out_degree для кожного вузла окремо
            total_degree = 0
            count_with_children = 0
            for node in self.G.nodes():
                degree = self.G.out_degree(node)
                if isinstance(degree, int) and degree > 0:
                    total_degree += degree
                    count_with_children += 1
            
            avg_branching = total_degree / count_with_children if count_with_children > 0 else 0
        else:
            max_depth = 0
            avg_branching = 0
        
        return {
            'total_nodes': total_nodes,
            'expansions': expansions,
            'backtracks': backtracks,
            'max_depth': max_depth,
            'avg_branching_factor': round(avg_branching, 2)
        }