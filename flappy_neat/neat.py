"""Own feed-forward NEAT: historical markings, speciation and structural mutation."""
from dataclasses import dataclass, field, asdict
import copy
import math

@dataclass
class Connection:
    source: int
    target: int
    weight: float
    enabled: bool = True

@dataclass
class Innovations:
    edges: dict = field(default_factory=dict)
    splits: dict = field(default_factory=dict)
    next_node: int = 6

    def edge(self, source, target):
        key = (source, target)
        if key not in self.edges:
            self.edges[key] = len(self.edges) + 1
        return self.edges[key]

    def split(self, innovation):
        if innovation not in self.splits:
            self.splits[innovation] = self.next_node
            self.next_node += 1
        return self.splits[innovation]

@dataclass
class Genome:
    nodes: dict
    connections: dict
    fitness: float = 0.

    def order(self):
        incoming = {n: 0 for n in self.nodes}
        outgoing = {n: [] for n in self.nodes}
        for c in self.connections.values():
            if c.enabled:
                incoming[c.target] += 1
                outgoing[c.source].append(c.target)
        ready = sorted(n for n, degree in incoming.items() if not degree)
        result = []
        while ready:
            n = ready.pop(0)
            result.append(n)
            for target in outgoing[n]:
                incoming[target] -= 1
                if not incoming[target]:
                    ready.append(target)
        if len(result) != len(self.nodes):
            raise ValueError('Cyclic network')
        return result

    def valid(self):
        if len(self.nodes) - 6 > 20 or len(self.connections) > 100:
            return False
        if not set(range(6)) <= self.nodes.keys():
            return False
        if len({(c.source, c.target) for c in self.connections.values()}) != len(self.connections):
            return False
        for c in self.connections.values():
            if c.source not in self.nodes or c.target not in self.nodes or c.target < 5 or c.source == 5:
                return False
            if not math.isfinite(c.weight):
                return False
        try:
            self.order()
            return all(math.isfinite(b) for b in self.nodes.values())
        except ValueError:
            return False

    def policy(self):
        order = self.order()
        incoming = {n: [] for n in order}
        for c in self.connections.values():
            if c.enabled:
                incoming[c.target].append((c.source, c.weight))
        compiled = [(n, self.nodes[n], incoming[n]) for n in order if n >= 5]
        def act(obs):
            values = dict(enumerate(obs))
            for n, bias, edges in compiled:
                z = bias + sum(values[s] * w for s, w in edges)
                values[n] = 1 / (1 + math.exp(-max(-60, min(60, z))))
            return values[5] > .5
        return act

    def key(self):
        return self.fitness, -sum(c.enabled for c in self.connections.values())

    def serialize(self):
        return dict(nodes=self.nodes, connections={i: asdict(c) for i, c in self.connections.items()}, fitness=self.fitness)

    @classmethod
    def deserialize(cls, data):
        g = cls({int(k): v for k, v in data['nodes'].items()},
                {int(k): Connection(**v) for k, v in data['connections'].items()}, data['fitness'])
        if not g.valid():
            raise ValueError('Invalid genome')
        return g


def initial(rng, registry):
    return Genome({i: 0. for i in range(6)},
                  {registry.edge(i, 5): Connection(i, 5, rng.uniform(-2, 2)) for i in range(5)})


def mutate(parent, rng, registry):
    g = copy.deepcopy(parent)
    g.fitness = 0.
    for c in g.connections.values():
        if rng.random() < .8:
            c.weight = max(-10, min(10, c.weight + rng.gauss(0, .4)))
    for n in g.nodes:
        if n >= 5 and rng.random() < .2:
            g.nodes[n] = max(-10, min(10, g.nodes[n] + rng.gauss(0, .3)))
    if rng.random() < .12:
        sources = [n for n in g.nodes if n != 5]
        targets = [n for n in g.nodes if n >= 5]
        existing = {(c.source, c.target) for c in g.connections.values()}
        for _ in range(20):
            s, t = rng.choice(sources), rng.choice(targets)
            if s == t or (s, t) in existing:
                continue
            innovation = registry.edge(s, t)
            g.connections[innovation] = Connection(s, t, rng.uniform(-2, 2))
            try:
                g.order()
                break
            except ValueError:
                del g.connections[innovation]
    if rng.random() < .06:
        enabled = [(i, c) for i, c in g.connections.items() if c.enabled]
        if enabled:
            i, c = rng.choice(enabled)
            n = registry.split(i)
            if n not in g.nodes:
                c.enabled = False
                g.nodes[n] = 0.
                g.connections[registry.edge(c.source, n)] = Connection(c.source, n, 1.)
                g.connections[registry.edge(n, c.target)] = Connection(n, c.target, c.weight)
    return g if g.valid() else copy.deepcopy(parent)


def crossover(a, b, rng):
    if a.key() < b.key() or (a.key() == b.key() and rng.random() < .5):
        a, b = b, a
    g = copy.deepcopy(a)
    for i, c in g.connections.items():
        if i in b.connections:
            other = b.connections[i]
            g.connections[i] = copy.deepcopy(rng.choice([c, other]))
            if not c.enabled or not other.enabled:
                g.connections[i].enabled = rng.random() >= .75
    for n in g.nodes:
        if n >= 5 and n in b.nodes:
            g.nodes[n] = rng.choice([a.nodes[n], b.nodes[n]])
    g.fitness = 0.
    return g if g.valid() else copy.deepcopy(a)


def distance(a, b):
    aa, bb = set(a.connections), set(b.connections)
    matching = aa & bb
    boundary = min(max(aa, default=0), max(bb, default=0))
    excess = sum(i > boundary for i in aa ^ bb)
    disjoint = len(aa ^ bb) - excess
    n = max(len(aa), len(bb))
    n = 1 if n < 20 else n
    w = sum(abs(a.connections[i].weight - b.connections[i].weight) for i in matching) / max(1, len(matching))
    return (excess + disjoint) / n + .4 * w


def speciate(population, enabled=True):
    groups = []
    for g in population:
        for group in groups:
            if not enabled or distance(g, group[0]) < 3.:
                group.append(g)
                break
        else:
            groups.append([g])
    return groups


def reproduce(groups, size, rng, registry):
    # One elite per species; remaining slots use fitness sharing (species mean).
    children = [copy.deepcopy(max(group, key=Genome.key)) for group in groups]
    weights = [sum(g.fitness for g in group) / len(group) for group in groups]
    if not any(weights):
        weights = [1.] * len(groups)
    while len(children) < size:
        group = rng.choices(groups, weights=weights, k=1)[0]
        def tournament():
            return max(rng.choices(group, k=3), key=Genome.key)
        parent = tournament()
        child = crossover(parent, tournament(), rng) if rng.random() < .75 else parent
        children.append(mutate(child, rng, registry))
    return children
