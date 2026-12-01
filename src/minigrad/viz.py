"""Visualizzazione del grafo computazionale in formato DOT (Graphviz)."""
from minigrad.value import Value

def collect(root):
    """Ritorna (nodes, edges): tutti i Value raggiungibili da root e le coppie (figlio, genitore)."""
    if not isinstance(root, Value):
        raise TypeError(f"{root} has no DAG")
    nodes: set[Value] = set() 
    arcs: set[tuple[Value, Value]] = set()
    def visit(v:Value):
        if v in nodes:
              return
        nodes.add(v)

        for neighbour in v._prev:
          if (neighbour, v) in arcs:
              return
          arcs.add((neighbour,v))
          visit(neighbour)

    visit(root)
    return nodes, arcs
            
                
def to_dot(root) -> str:
    """Ritorna una stringa in linguaggio DOT che descrive il grafo di root."""
    nodes, edges = collect(root)
    lines = ["digraph G {", "  rankdir=LR;"]

    for v in nodes:
        uid = str(id(v))
        lines.append(f'  "{uid}" [label="{v.label} | data {v.data:.4f} | grad {v.grad:.4f}"];')
        if v._op:
            op_id = f"{uid}_op"
            lines.append(f'  "{op_id}" [label="{v._op}"];')
            lines.append(f'  "{op_id}" -> "{uid}";')

    for child, parent in edges:
        lines.append(f'  "{id(child)}" -> "{id(parent)}_op";')

    lines.append("}")
    return "\n".join(lines)
