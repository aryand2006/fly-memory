
import argparse
import csv
import random
import time

import numpy as np

from collections import Counter, deque
from itertools import product
from statistics import mean, stdev

from experiment12 import (
    step, execute, task, inputs, verify, NAMES
)


OPS = tuple(i for i in range(12) if i != 10)

N = len(NAMES)

SUB = bytes((i - 1) % 11 for i in range(256))
DIV = bytes((4 * i) % 11 for i in range(256))

MODELS = [
    "cold", "prior", "episodic",
    "flat", "hierarchical", "routed flat",
    "routed hierarchical", "no loop"
]

KINDS = [
    "early", "transfer", "composition", "unrelated"
]


def inverse(x, p):
    if p == 1:
        return step(x, 2)

    if p == 2:
        return step(x, 1)

    if p == 4:
        m = (len(x) + 1) // 2
        y = bytearray(len(x))
        y[::2] = x[:m]
        y[1::2] = x[m:]
        return bytes(y)

    if p == 5:
        return x.translate(SUB)

    if p == 6:
        return x.translate(DIV)

    if p == 8:
        return step(x, 9)

    if p == 9:
        return step(x, 8)

    if p == 11:
        return bytes(
            (v - i) % 11
            for i, v in enumerate(x)
        )

    return step(x, p)


def undo(xs, program):
    for p in reversed(program):
        xs = tuple(inverse(x, p) for x in xs)

    return xs


def check():
    rng = random.Random(1)
    x = inputs(rng, 100, 5, 24)

    for p in OPS:
        assert undo(execute(x, (p,)), (p,)) == x
        assert execute(undo(x, (p,)), (p,)) == x


def world(seed):
    rng = random.Random(seed)
    ref = inputs(rng, 12, 5, 18)

    def sig(p):
        return execute(ref, p)

    seen = {
        sig(p)
        for k in range(2)
        for p in product(OPS, repeat=k)
    }

    def discover(factory):
        for _ in range(4000):
            p = factory()
            s = sig(p)

            if s not in seen:
                seen.add(s)
                return p

        raise RuntimeError("Could not create motif")

    base = [
        discover(
            lambda: tuple(rng.sample(OPS, 2))
        )
        for _ in range(4)
    ]

    def higher():
        a, b = rng.sample(base, 2)
        return a + (rng.choice(OPS),) + b

    high = [discover(higher) for _ in range(4)]

    def deeper():
        a = rng.choice(high)
        b = rng.choice(base)
        p = (rng.choice(OPS),)

        if rng.random() < .5:
            return a + p + b

        return b + p + a

    deep = [discover(deeper) for _ in range(4)]

    used = seen | {
        sig(p)
        for p in product(OPS, repeat=2)
    }

    def make(factory, kind):
        for _ in range(4000):
            p = factory()
            s = sig(p)

            if s not in used:
                used.add(s)
                return task(p, rng, kind, [])

        raise RuntimeError(
            f"Could not create {kind} problem"
        )

    def wrap(p, n):
        for _ in range(n):
            a = (rng.choice(OPS),)

            if rng.random() < .5:
                p = a + p
            else:
                p = p + a

        return p

    train = []

    for motifs in (base, high, deep):
        block = []

        for m in motifs:
            for _ in range(4):
                block.append(make(
                    lambda: wrap(
                        m, rng.choice([1, 1, 1, 2])
                    ),
                    "acquisition"
                ))

        rng.shuffle(block)
        train.append(block)

    tests = []

    for name, motifs in [
        ("early", base), ("transfer", high)
    ]:
        for m in motifs:
            for _ in range(2):
                tests.append(make(
                    lambda: wrap(m, 2), name
                ))

    for m in deep:
        for _ in range(2):
            def compose():
                b = rng.choice(base)

                if rng.random() < .5:
                    return m + b

                return b + m

            tests.append(make(
                compose, "composition"
            ))

    def unrelated():
        while True:
            p = tuple(
                rng.choice(OPS)
                for _ in range(rng.choice([6, 8]))
            )

            if not any(
                p[i:i+2] in base
                for i in range(len(p)-1)
            ):
                return p

    for _ in range(8):
        tests.append(make(unrelated, "unrelated"))

    return train, tests, (base, high, deep)


def contains(p, sub):
    k = len(sub)

    return any(
        p[i:i+k] == sub
        for i in range(len(p)-k+1)
    )


class Library:
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.defs = []
        self.full = []

        rng = random.Random(seed + 50000)
        self.ref = inputs(rng, 12, 5, 24)

        self.signatures = {
            execute(self.ref, p)
            for p in [(), *((i,) for i in OPS)]
        }

    def size(self):
        return sum(len(p) + 1 for p in self.defs)

    def expanded(self):
        return sum(map(len, self.full))

    def nested(self):
        return sum(
            any(i >= N for i in p)
            for p in self.defs
        )

    def expand(self, p):
        out = []

        for i in p:
            if i < N:
                out.append(i)
            else:
                out.extend(self.full[i-N])

        return tuple(out)

    def add(self, definition):
        p = self.expand(definition)

        if not 2 <= len(p) <= 12:
            return False

        if self.size() + len(definition) + 1 > self.capacity:
            return False

        s = execute(self.ref, p)

        if s in self.signatures:
            return False

        self.signatures.add(s)
        self.defs.append(definition)
        self.full.append(p)

        return True

    def compress(self, program):
        order = sorted(
            range(len(self.full)),
            key=lambda j: -len(self.full[j])
        )

        out = []
        i = 0

        while i < len(program):
            for j in order:
                p = self.full[j]

                if program[i:i+len(p)] == p:
                    out.append(N + j)
                    i += len(p)
                    break

            else:
                out.append(program[i])
                i += 1

        return tuple(out)

    def consolidate(self, programs, hierarchical):
        for _ in range(6):
            count = Counter()

            for p in programs:
                seq = (
                    self.compress(p)
                    if hierarchical else p
                )

                lengths = (
                    (2, 3)
                    if hierarchical
                    else range(2, 13)
                )

                parts = {
                    seq[i:i+k]
                    for k in lengths
                    for i in range(len(seq)-k+1)
                }

                count.update(parts)

            candidates = [
                p for p in count
                if count[p] >= 2
                and (len(p)-1)*count[p] >= len(p)
            ]

            candidates.sort(
                key=lambda p: (
                    (len(p)-1)*count[p] - len(p),
                    count[p],
                    len(p)
                ),
                reverse=True
            )

            for p in candidates:
                if self.add(p):
                    break
            else:
                break


def feature(x, y):
    a = [
        np.frombuffer(v, dtype=np.uint8)
        .astype(np.int16)
        for v in x
    ]

    b = [
        np.frombuffer(v, dtype=np.uint8)
        .astype(np.int16)
        for v in y
    ]

    target = np.concatenate(b)
    f = []

    for rev in (False, True):
        for shift in (-2, -1, 0, 1, 2):
            source = np.concatenate([
                np.roll(v[::-1] if rev else v, shift)
                for v in a
            ])

            for scale in (1, 3, 10):
                z = np.bincount(
                    (target - scale * source) % 11,
                    minlength=11
                )

                f.extend(z / len(target))

    f.extend([
        mean(
            sorted(v) == sorted(w)
            for v, w in zip(x, y)
        ),
        mean(
            sum(v) % 11 == sum(w) % 11
            for v, w in zip(x, y)
        )
    ])

    return np.array(f, dtype=np.float32)


def bidirectional(x, y, macros, uni, bi, budget):
    if x == y:
        return (), 0

    states = [{x: ()}, {y: ()}]
    queues = [deque([x]), deque([y])]

    cost = 0

    while all(queues) and cost < budget:
        side = int(len(queues[1]) < len(queues[0]))

        s = queues[side].popleft()
        path = states[side][s]

        if side == 0:
            last = path[-1] if path else -1

            ops = sorted(
                OPS,
                key=lambda p: (
                    -bi[last, p], -uni[p], p
                )
            )

        else:
            first = path[0] if path else -1

            ops = sorted(
                OPS,
                key=lambda p: (
                    -bi[p, first], -uni[p], p
                )
            )

        actions = macros + [(p,) for p in ops]

        for action in actions:
            if cost + len(action) > budget:
                continue

            cost += len(action)

            if side == 0:
                z = execute(s, action)
                new = path + action

            else:
                z = undo(s, action)
                new = action + path

            other = states[1-side]

            if z in other:
                if side == 0:
                    return new + other[z], cost

                return other[z] + new, cost

            if z not in states[side]:
                states[side][z] = new
                queues[side].append(z)

    return None, cost


class Agent:
    def __init__(self, name, capacity, seed):
        self.name = name
        self.capacity = capacity
        self.seed = seed

        self.lib = Library(capacity, seed)

        self.programs = []
        self.features = []

        self.uni = Counter()
        self.bi = Counter()

    def hierarchical(self):
        return self.name in (
            "hierarchical",
            "routed hierarchical",
            "no loop"
        )

    def routed(self):
        return self.name in (
            "routed flat",
            "routed hierarchical",
            "no loop"
        )

    def observe(self, t, program):
        if self.name == "cold":
            return

        self.programs.append(program)

        if self.routed():
            self.features.append(
                feature(t["x"], t["y"])
            )

        self.uni.update(program)
        self.bi.update(zip(program, program[1:]))

    def consolidate(self):
        if self.name in ("cold", "prior"):
            return

        if self.name == "episodic":
            self.lib = Library(
                self.capacity, self.seed
            )

            for p in reversed(self.programs):
                self.lib.add(p)

            return

        self.lib.consolidate(
            self.programs, self.hierarchical()
        )

    def rank(self, t):
        macros = self.lib.full

        if not macros:
            return []

        usage = np.array([
            [
                contains(p, m)
                for m in macros
            ]
            for p in self.programs
        ], dtype=np.float32)

        frequency = usage.mean(0)

        if self.routed() and self.features:
            q = feature(t["x"], t["y"])
            f = np.stack(self.features)

            distance = np.linalg.norm(
                f - q, axis=1
            )

            near = np.argsort(distance)[:8]

            scale = max(
                1e-6, np.median(distance)
            )

            weights = np.exp(
                -distance[near] / scale
            )

            score = (
                weights @ usage[near]
                / weights.sum().clip(min=1e-8)
            )

            score += .15 * frequency

        else:
            score = frequency

        order = np.argsort(-score, kind="stable")

        return [macros[i] for i in order]

    def solve(self, t, budget, shortlist, acquire):
        if acquire and self.name == "no loop":
            macros = []
        else:
            macros = self.rank(t)

        if self.routed() and macros:
            selected = macros[:shortlist]

            p, cost = bidirectional(
                t["x"], t["y"],
                selected, self.uni, self.bi,
                int(.75 * budget)
            )

            if p is not None:
                return p, cost

            p, extra = bidirectional(
                t["x"], t["y"], [],
                self.uni, self.bi,
                budget - cost
            )

            return p, cost + extra

        return bidirectional(
            t["x"], t["y"],
            macros, self.uni, self.bi,
            budget
        )


def evaluate(agent, t, budget, shortlist):
    start = time.perf_counter()

    p, cost = agent.solve(
        t, budget, shortlist, False
    )

    clean, shifted = verify(t, p)

    return {
        "match": int(p is not None),
        "clean": int(clean),
        "shifted": int(shifted),
        "solved": int(clean and shifted),
        "cost": cost,
        "length": len(p) if p is not None else -1,
        "seconds": time.perf_counter() - start
    }


def acquisition(agent, tasks, budget, shortlist):
    start = time.perf_counter()

    solved, cost = 0, 0

    for i, t in enumerate(tasks):
        p, c = agent.solve(
            t, budget, shortlist, True
        )

        cost += c

        if all(verify(t, p)):
            agent.observe(t, p)
            solved += 1

        if (i+1) % 4 == 0 or i+1 == len(tasks):
            agent.consolidate()

    return {
        "acquired": solved,
        "available": len(tasks),
        "acquire_cost": cost,
        "acquire_seconds": time.perf_counter() - start,
        "archive": len(agent.programs),
        "skills": len(agent.lib.full),
        "nested": agent.lib.nested(),
        "storage": agent.lib.size(),
        "expanded": agent.lib.expanded(),
        "max_length": max(
            map(len, agent.lib.full), default=0
        )
    }


def run_world(seed, args):
    train, tests, motifs = world(seed)

    agents = {
        name: Agent(name, args.capacity, seed)
        for name in MODELS
    }

    rows, history = [], []

    print(f"\nWORLD {seed}", flush=True)

    for stage, tasks in enumerate(train, 1):
        print(f"\nPHASE {stage}", flush=True)

        for name, agent in agents.items():
            a = acquisition(
                agent, tasks, args.acquire,
                args.shortlist
            )

            a.update({
                "seed": seed,
                "stage": stage,
                "model": name
            })

            history.append(a)

            print(
                f"{name:<22} "
                f"learned={a['acquired']:2}/{len(tasks)} "
                f"skills={a['skills']:2} "
                f"nested={a['nested']:2} "
                f"maxlen={a['max_length']:2} "
                f"storage={a['storage']:3}",
                flush=True
            )

        oracle = Agent(
            "oracle", args.capacity, seed
        )

        oracle.uni = agents["prior"].uni
        oracle.bi = agents["prior"].bi
        oracle.programs = agents["prior"].programs

        for group in motifs[:stage]:
            for p in group:
                oracle.lib.add(p)

        for name, agent in {
            **agents, "oracle": oracle
        }.items():
            result = []

            for i, t in enumerate(tests):
                r = evaluate(
                    agent, t, args.budget,
                    args.shortlist
                )

                r.update({
                    "seed": seed,
                    "stage": stage,
                    "model": name,
                    "task": i,
                    "kind": t["kind"]
                })

                result.append(r)

            rows.extend(result)

            scores = [
                mean(
                    r["solved"] for r in result
                    if r["kind"] == k
                )
                for k in KINDS
            ]

            print(
                f"  {name:<22}" +
                " ".join(
                    f"{s:7.1%}" for s in scores
                ),
                flush=True
            )

    return rows, history


def save(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        w.writeheader()
        w.writerows(rows)


def summarize(rows, history, args):
    names = MODELS + ["oracle"]

    for stage in (1, 2, 3):
        print(f"\nPHASE {stage}: HELD-OUT RESULTS")

        print(
            "model                   "
            " early transfer compose unrelated"
            "   mean    cost    ms"
        )

        for name in names:
            a = [
                r for r in rows
                if r["model"] == name
                and r["stage"] == stage
            ]

            scores = [
                mean(
                    r["solved"] for r in a
                    if r["kind"] == k
                )
                for k in KINDS
            ]

            print(
                f"{name:<24}" +
                " ".join(f"{s:7.1%}" for s in scores) +
                f" {mean(r['solved'] for r in a):7.1%}" +
                f" {mean(r['cost'] for r in a):7.0f}" +
                f" {1000*mean(r['seconds'] for r in a):7.2f}"
            )

    print("\nACQUISITION SUCCESS")

    for name in MODELS:
        values = []

        for stage in (1, 2, 3):
            a = [
                r for r in history
                if r["model"] == name
                and r["stage"] == stage
            ]

            values.append(
                sum(r["acquired"] for r in a)
                / sum(r["available"] for r in a)
            )

        print(
            f"{name:<24}" +
            " -> ".join(f"{v:.1%}" for v in values)
        )

    print("\nFINAL SKILL LIBRARIES")

    print(
        "model                    skills"
        " nested storage expanded maxlen"
    )

    for name in MODELS:
        a = [
            r for r in history
            if r["model"] == name and r["stage"] == 3
        ]

        print(
            f"{name:<24}" + " ".join(
                f"{mean(r[k] for r in a):7.1f}"
                for k in [
                    "skills", "nested", "storage",
                    "expanded", "max_length"
                ]
            )
        )

    seeds = sorted({r["seed"] for r in rows})

    def scores(name, stage, kind):
        return np.array([
            mean(
                r["solved"] for r in rows
                if r["model"] == name
                and r["stage"] == stage
                and r["kind"] == kind
                and r["seed"] == seed
            )
            for seed in seeds
        ])

    print(
        "\nPRIMARY: composition after phase 3"
        f" | budget={args.budget:,}"
    )

    primary = scores(
        "routed hierarchical", 3, "composition"
    )

    for name in names:
        a = scores(name, 3, "composition")
        d = primary - a

        se = (
            stdev(d) / len(d)**.5
            if len(d) > 1 else float("nan")
        )

        print(
            f"{name:<24}{a.mean():7.1%}"
            f" | delta={d.mean():+7.1%}"
            f" | SE={se:.1%}"
        )

    print("\nFIRST-PHASE RETENTION")

    for name in names:
        a = [
            scores(name, stage, "early").mean()
            for stage in (1, 2, 3)
        ]

        print(
            f"{name:<24}" +
            " -> ".join(f"{v:.1%}" for v in a)
        )


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--start-seed", type=int, default=200)
    p.add_argument("--budget", type=int, default=12000)
    p.add_argument("--acquire", type=int, default=20000)
    p.add_argument("--capacity", type=int, default=96)
    p.add_argument("--shortlist", type=int, default=4)
    p.add_argument("--output", default="results13")

    args = p.parse_args()

    assert min(
        args.seeds, args.budget,
        args.acquire, args.capacity,
        args.shortlist
    ) > 0

    check()

    rows, history = [], []

    for i in range(args.seeds):
        r, h = run_world(
            args.start_seed + i, args
        )

        rows.extend(r)
        history.extend(h)

        save(args.output + ".csv", rows)
        save(args.output + "-learning.csv", history)

        print(
            f"\nworld {i+1}/{args.seeds} complete",
            flush=True
        )

    summarize(rows, history, args)


if __name__ == "__main__":
    main()
