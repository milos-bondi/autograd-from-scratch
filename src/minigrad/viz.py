"""Export computation graphs in Graphviz DOT format."""
from minigrad.value import Value

def collect(root):
    """Return graph nodes and directed child-to-parent edges reachable from root."""
    if not isinstance(root, Value):
        raise TypeError(f"{root} has no DAG")
    nodes: set[Value] = set()
    arcs: set[tuple[Value, Value]] = set()

    def visit(value: Value):
        if value in nodes:
            return
        nodes.add(value)
        for child in value._prev:
            arcs.add((child, value))
            visit(child)

    visit(root)
    return nodes, arcs
            
                
def to_dot(root) -> str:
    """Return a DOT string describing the computation graph rooted at ``root``."""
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
