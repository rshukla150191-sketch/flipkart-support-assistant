"""
Minimal drop-in shim matching the subset of langgraph.graph's StateGraph API
that graph.py uses (add_node, set_entry_point, add_edge,
add_conditional_edges, compile().invoke()). Activated automatically only when
`import langgraph` fails (e.g. no internet to pip install it in this sandbox).
`pip install langgraph` makes graph.py use the real library with zero code
changes, since the call signatures match.
"""

END = "__END__"


class _CompiledGraph:
    def __init__(self, nodes, edges, cond_edges, entry):
        self.nodes = nodes
        self.edges = edges
        self.cond_edges = cond_edges
        self.entry = entry

    def invoke(self, state: dict) -> dict:
        current = self.entry
        state = dict(state)
        visited_guard = 0
        while current != END:
            visited_guard += 1
            if visited_guard > 50:
                raise RuntimeError("graph did not terminate (possible cycle)")
            fn = self.nodes[current]
            state = fn(state)
            if current in self.cond_edges:
                condition_fn, mapping = self.cond_edges[current]
                key = condition_fn(state)
                current = mapping[key]
            else:
                current = self.edges.get(current, END)
        return state


class StateGraph:
    def __init__(self, state_schema):
        self.state_schema = state_schema
        self.nodes = {}
        self.edges = {}
        self.cond_edges = {}
        self.entry = None

    def add_node(self, name, fn):
        self.nodes[name] = fn

    def set_entry_point(self, name):
        self.entry = name

    def add_edge(self, a, b):
        self.edges[a] = b

    def add_conditional_edges(self, name, condition_fn, mapping):
        self.cond_edges[name] = (condition_fn, mapping)

    def compile(self):
        return _CompiledGraph(self.nodes, self.edges, self.cond_edges, self.entry)
