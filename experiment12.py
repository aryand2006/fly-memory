
import argparse
import csv
import random
import time

from collections import Counter, deque
from itertools import accumulate, product
from statistics import mean, stdev


NAMES = [
    "reverse", "left", "right", "swap_pairs",
    "even_first", "add", "multiply", "negate",
    "prefix", "difference", "blend", "position"
]

N = len(NAMES)

ADD = bytes((i + 1) % 11 for i in range(256))
MUL = bytes((3 * i) % 11 for i in range(256))
NEG = bytes(-i % 11 for i in range(256))


def step(x, p):
    if p == 0:
        return x[::-1]

    if p == 1:
        return x[1:] + x[:1]

    if p == 2:
        return x[-1:] + x[:-1]

    if p == 3:
        y = bytearray(x)

        for i in range(0, len(y) - 1, 2):
            y[i], y[i+1] = y[i+1], y[i]

        return bytes(y)

    if p == 4:
        return x[::2] + x[1::2]

    if p == 5:
        return x.translate(ADD)

    if p == 6:
        return x.translate(MUL)

    if p == 7:
        return x.translate(NEG)

    if p == 8:
        return bytes(v % 11 for v in accumulate(x))

    if p == 9:
        return bytes(
            (a - b) % 11
            for a, b in zip(x, b"\0" + x)
        )

    if p == 10:
        return bytes(
            (a + 2 * b) % 11
            for a, b in zip(x, x[-1:] + x[:-1])
        )

    if p == 11:
        return bytes(
            (v + i) % 11
            for i, v in enumerate(x)
        )

    raise ValueError(p)


def execute(xs, program):
    for p in program:
        xs = tuple(step(x, p) for x in xs)

    return xs


def inputs(rng, n, lo=5, hi=10):
    return tuple(
        bytes(
            rng.randrange(11)
            for _ in range(rng.randint(lo, hi))
        )
        for _ in range(n)
    )


def describe(p):
    return " -> ".join(NAMES[i] for i in p)


def task(program, rng, kind, need):
    x = inputs(rng, 5)
    test = inputs(rng, 12)
    long = inputs(rng, 12, 13, 24)

    return {
        "x": x,
        "y": execute(x, program),
        "test": test,
        "answer": execute(test, program),
        "long": long,
        "long_answer": execute(long, program),
        "kind": kind,
        "need": tuple(need)
    }


def world(seed):
    rng = random.Random(seed)
    ref = inputs(rng, 8)

    def signature(p):
        return execute(ref, p)

    singles = {
        signature(p)
        for k in range(2)
        for p in product(range(N), repeat=k)
    }

    used = {
        signature(p)
        for k in range(3)
        for p in product(range(N), repeat=k)
    }

    motifs = []
    seen = set(singles)

    while len(motifs) < 6:
        p = tuple(rng.sample(range(N), 2))
        s = signature(p)

        if s not in seen:
            seen.add(s)
            motifs.append(p)

    def make(factory, kind, need):
        for _ in range(2000):
            p = factory()
            s = signature(p)

            if s in used:
                continue

            used.add(s)
            return task(p, rng, kind, need)

        raise RuntimeError("Task generation exhausted")

    train = [[], [], []]

    for i, m in enumerate(motifs):
        for _ in range(4):
            def factory():
                a = (rng.randrange(N),)

                if rng.random() < .5:
                    return a + m

                return m + a

            train[i // 2].append(
                make(factory, "acquire", [i])
            )

    for block in train:
        rng.shuffle(block)

    tests = []

    for i, m in enumerate(motifs):
        for _ in range(2):
            def factory():
                return (
                    (rng.randrange(N),) +
                    m +
                    (rng.randrange(N),)
                )

            tests.append(
                make(factory, "transfer", [i])
            )

    pairs = [
        (0, 1), (0, 2), (1, 3),
        (2, 3), (2, 4), (4, 5)
    ]

    for i, j in pairs:
        for _ in range(2):
            def factory():
                a, b = motifs[i], motifs[j]

                if rng.random() < .5:
                    a, b = b, a

                return a + (rng.randrange(N),) + b

            tests.append(
                make(factory, "composition", [i, j])
            )

    def unrelated():
        while True:
            p = tuple(
                rng.randrange(N)
                for _ in range(5)
            )

            if not any(
                p[i:i+2] in motifs
                for i in range(len(p)-1)
            ):
                return p

    for _ in range(6):
        tests.append(
            make(unrelated, "unrelated", [])
        )

    return train, tests, motifs


def order(programs):
    uni = Counter()
    bi = Counter()

    for p in programs:
        uni.update(p)
        bi.update(zip(p, p[1:]))

    return {
        last: sorted(
            range(N),
            key=lambda p: (
                -bi[last, p],
                -uni[p],
                p
            )
        )
        for last in [-1, *range(N)]
    }


def search(x, y, macros, prior, budget):
    if x == y:
        return (), 0

    q = deque([(x, ())])
    seen = {x: 0}
    cost = 0

    while q:
        state, program = q.popleft()

        if len(program) > seen[state]:
            continue

        last = program[-1] if program else -1

        actions = macros + [
            (p,) for p in prior[last]
        ]

        for action in actions:
            length = len(program) + len(action)

            if length > 7:
                continue

            if cost + len(action) > budget:
                return None, cost

            cost += len(action)

            result = execute(state, action)
            candidate = program + action

            if result == y:
                return candidate, cost

            if length >= seen.get(result, 100):
                continue

            seen[result] = length
            q.append((result, candidate))

    return None, cost


def verify(t, p):
    if p is None:
        return False, False

    clean = execute(
        t["test"], p
    ) == t["answer"]

    shifted = execute(
        t["long"], p
    ) == t["long_answer"]

    return clean, shifted


def fit(candidates, budget):
    selected = []
    used = 0

    for p in candidates:
        if p in selected:
            continue

        if used + len(p) <= budget:
            selected.append(p)
            used += len(p)

    return selected


def consolidate(programs, budget):
    count = Counter()

    for p in programs:
        parts = {
            p[i:i+k]
            for k in (2, 3)
            for i in range(len(p)-k+1)
        }

        count.update(parts)

    candidates = [
        p for p in count
        if count[p] >= 2
    ]

    candidates.sort(
        key=lambda p: (
            (len(p)-1) * count[p] - len(p),
            count[p],
            len(p),
            p
        ),
        reverse=True
    )

    return fit(candidates, budget)


def randomized(library, seed):
    rng = random.Random(seed)
    out = []

    for skill in library:
        while True:
            p = tuple(
                rng.randrange(N)
                for _ in skill
            )

            if p not in out and p not in library:
                out.append(p)
                break

    return out


def evaluate(t, macros, prior, budget):
    start = time.perf_counter()

    p, cost = search(
        t["x"], t["y"],
        macros, prior, budget
    )

    elapsed = time.perf_counter() - start
    clean, shifted = verify(t, p)

    return {
        "cost": cost,
        "match": int(p is not None),
        "clean": int(clean),
        "shifted": int(shifted),
        "solved": int(clean and shifted),
        "seconds": elapsed
    }


def success(row, budget):
    return int(
        row["solved"] and row["cost"] <= budget
    )


def groups(row, stage):
    kind = row["kind"]
    need = row["need"]
    known = max(need, default=-1) < 2 * stage

    out = [kind]

    if kind == "transfer":
        out.append(
            "known transfer" if known
            else "future transfer"
        )

        if max(need) < 2:
            out.append("first-phase retention")

    if kind == "composition":
        out.append(
            "known composition" if known
            else "future composition"
        )

    return out


def report(rows, stage, budgets):
    subset = [
        r for r in rows
        if r["stage"] == stage
    ]

    names = list(dict.fromkeys(
        r["model"] for r in subset
    ))

    print(f"\nPHASE {stage}")

    for budget in budgets:
        print(f"\ncompute budget: {budget:,}")

        print(
            "model          transfer"
            " compose   retain"
            "   future unrelated"
        )

        for name in names:
            a = [
                r for r in subset
                if r["model"] == name
            ]

            scores = []

            for group in [
                "known transfer",
                "known composition",
                "first-phase retention",
                "future transfer",
                "unrelated"
            ]:
                values = [
                    success(r, budget)
                    for r in a
                    if group in groups(r, stage)
                ]

                scores.append(
                    mean(values) if values
                    else float("nan")
                )

            print(
                f"{name:<15}" +
                " ".join(
                    f"{v:8.1%}" for v in scores
                )
            )


def run_world(seed, budgets, capacity, acquire):
    train, tests, motifs = world(seed)

    experience = []
    rows = []
    flat = order([])
    max_budget = max(budgets)

    cold = [
        evaluate(t, [], flat, max_budget)
        for t in tests
    ]

    print(f"\nWORLD {seed}", flush=True)

    for stage in range(1, 4):
        learned = 0
        acquisition_cost = 0

        for t in train[stage-1]:
            p, cost = search(
                t["x"], t["y"],
                [], flat, acquire
            )

            acquisition_cost += cost

            if all(verify(t, p)):
                experience.append(p)
                learned += 1

        prior = order(experience)

        skills = consolidate(
            experience, capacity
        )

        episodes = fit(
            reversed(experience), capacity
        )

        random_skills = randomized(
            skills, seed * 100 + stage
        )

        oracle = fit(
            motifs[:2*stage], capacity
        )

        models = {
            "flat": ([], flat),
            "prior": ([], prior),
            "episodic": (episodes, prior),
            "random": (random_skills, prior),
            "skills": (skills, prior),
            "oracle": (oracle, prior)
        }

        print(
            f"\nphase {stage}: "
            f"acquired {learned}/8 "
            f"| acquisition cost "
            f"{acquisition_cost:,}",
            flush=True
        )

        print(
            f"skill storage: "
            f"{sum(map(len, skills))}/{capacity}"
        )

        for p in skills:
            print("  ", describe(p))

        for name, (library, ranking) in models.items():
            start = time.perf_counter()

            for i, t in enumerate(tests):
                if name == "flat":
                    result = cold[i].copy()

                else:
                    result = evaluate(
                        t, library,
                        ranking, max_budget
                    )

                result.update({
                    "seed": seed,
                    "stage": stage,
                    "model": name,
                    "task": i,
                    "kind": t["kind"],
                    "need": t["need"],
                    "memory_tokens": sum(
                        map(len, library)
                    )
                })

                rows.append(result)

            print(
                f"  {name:<12} complete "
                f"({time.perf_counter()-start:.1f}s)",
                flush=True
            )

    return rows


def compare(rows, seeds, budget):
    print(
        "\nPRIMARY: composition after phase 3"
        f" at budget {budget:,}"
    )

    models = [
        "flat", "prior", "episodic",
        "random", "skills", "oracle"
    ]

    scores = {}

    for name in models:
        scores[name] = [
            mean([
                success(r, budget)
                for r in rows
                if r["seed"] == seed
                and r["stage"] == 3
                and r["model"] == name
                and r["kind"] == "composition"
            ])
            for seed in seeds
        ]

    for name in models:
        print(
            f"{name:<12}"
            f"{mean(scores[name]):7.1%}"
        )

    print("\npaired gains: skills - control")

    for name in models:
        if name == "skills":
            continue

        d = [
            a - b
            for a, b in zip(
                scores["skills"], scores[name]
            )
        ]

        if len(d) > 1:
            se = stdev(d) / len(d)**.5

            print(
                f"{name:<12}"
                f"{mean(d):+7.1%}"
                f" | SE {se:.1%}"
            )

        else:
            print(
                f"{name:<12}"
                f"{mean(d):+7.1%}"
            )

    print("\nfirst-phase skill retention")

    for name in ("prior", "episodic", "skills"):
        values = []

        for stage in (1, 2, 3):
            values.append(mean([
                success(r, budget)
                for r in rows
                if r["model"] == name
                and r["stage"] == stage
                and r["kind"] == "transfer"
                and max(r["need"]) < 2
            ]))

        print(
            f"{name:<12}" +
            " -> ".join(
                f"{v:.1%}" for v in values
            )
        )


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--seeds", type=int, default=8
    )

    p.add_argument(
        "--budgets", type=int, nargs="+",
        default=[1000, 4000, 8000]
    )

    p.add_argument(
        "--capacity", type=int, default=24
    )

    p.add_argument(
        "--acquire", type=int, default=20000
    )

    p.add_argument(
        "--start-seed", type=int, default=100
    )

    p.add_argument(
        "--output", default="results12.csv"
    )

    args = p.parse_args()

    assert args.seeds > 0
    assert min(args.budgets) > 0
    assert args.capacity >= 2

    seeds = list(range(
        args.start_seed,
        args.start_seed + args.seeds
    ))

    rows = []

    for i, seed in enumerate(seeds):
        rows.extend(run_world(
            seed,
            sorted(args.budgets),
            args.capacity,
            args.acquire
        ))

        with open(
            args.output, "w", newline=""
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )

            writer.writeheader()
            writer.writerows(rows)

        print(
            f"\nworld {i+1}/{len(seeds)} complete",
            flush=True
        )

    for stage in (1, 2, 3):
        report(
            rows, stage,
            sorted(args.budgets)
        )

    primary = (
        4000 if 4000 in args.budgets
        else sorted(args.budgets)[
            len(args.budgets)//2
        ]
    )

    compare(rows, seeds, primary)

    print(f"\nsaved {args.output}")


if __name__ == "__main__":
    main()
