
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from memory10 import (
    normalize, encoders, Exact, Index, Plastic
)


METRICS = [
    "clean", "noisy", "semantic",
    "updated", "updated_semantic",
    "untouched", "interference", "stale"
]


def data(n):
    path = Path("embeddings10.npz")

    if path.exists():
        with np.load(path) as d:
            if len(d["keys"]) >= n:
                return (
                    d["keys"][:n],
                    d["queries"][:n]
                )

    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    ds = load_dataset(
        "sentence-transformers/natural-questions",
        split="train"
    ).shuffle(seed=410)

    passages, questions = [], []
    seen_p, seen_q = set(), set()

    for row in ds:
        p = row["answer"].strip()
        q = row["query"].strip()

        hp = " ".join(p.lower().split())
        hq = " ".join(q.lower().split())

        if not p or not q:
            continue
        if hp in seen_p or hq in seen_q:
            continue

        seen_p.add(hp)
        seen_q.add(hq)

        passages.append(p)
        questions.append(q)

        if len(passages) == n:
            break

    if len(passages) < n:
        raise ValueError(
            f"Only {len(passages)} unique pairs available"
        )

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    keys = model.encode(
        passages, batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype(np.float32)

    queries = model.encode(
        questions, batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype(np.float32)

    np.savez(path, keys=keys, queries=queries)

    return keys, queries


def noisy(x, seed):
    rng = np.random.default_rng(seed)
    mask = rng.random(x.shape) > .30
    return normalize(x * mask).astype(np.float32)


def task(keys, queries, nq, seed):
    rng = np.random.default_rng(seed)
    n = len(keys)

    order = rng.permutation(n)
    probe = order[:min(nq, n)]

    count = min(max(2, n // 10), nq, n - 1)
    changed = order[:count]
    untouched = order[count:count+nq]
    new = np.roll(changed, 1)

    return {
        "keys": keys,
        "queries": queries[probe],
        "noisy": noisy(keys[probe], seed + 1),
        "probe": probe,
        "changed": changed,
        "updated_queries": queries[changed],
        "untouched": untouched,
        "new": new
    }


def transform(t, fn):
    out = t.copy()

    for key in (
        "keys", "queries",
        "noisy", "updated_queries"
    ):
        out[key] = fn(t[key])

    return out


def crop(t, k):
    return transform(t, lambda x: x[:, :k])


def score(model, t):
    ids = t["probe"]
    changed = t["changed"]
    untouched = t["untouched"]
    new = t["new"]
    x = t["keys"]

    start = time.perf_counter()

    clean = np.mean(
        model.predict(x[ids]) == ids
    )

    noise = np.mean(
        model.predict(t["noisy"]) == ids
    )

    semantic = np.mean(
        model.predict(t["queries"]) == ids
    )

    elapsed = time.perf_counter() - start

    before = np.mean(
        model.predict(x[untouched]) == untouched
    )

    start = time.perf_counter()

    model.update(changed, x[changed], new)

    update_ms = (
        1000 * (time.perf_counter() - start)
        / len(changed)
    )

    updated = model.predict(x[changed])

    updated_semantic = np.mean(
        model.predict(t["updated_queries"]) == new
    )

    after = np.mean(
        model.predict(x[untouched]) == untouched
    )

    result = np.array([
        clean, noise, semantic,
        np.mean(updated == new),
        updated_semantic,
        after,
        before - after,
        np.mean(updated == changed)
    ])

    return result, (
        1000 * elapsed / (3 * len(ids))
    ), update_ms


def objective(s):
    return (
        .15 * s[0] +
        .20 * s[1] +
        .30 * s[2] +
        .20 * s[3] +
        .15 * s[5]
    )


def tune(t, width, name):
    candidates = []

    for k in (16, 32, 64):
        a = crop(t, k)

        for digits in (2, 3, 4):
            for rule in ("hebb", "margin"):
                model = Plastic(
                    a["keys"], width, digits, rule
                )

                s, _, _ = score(model, a)
                config = (k, digits, rule)

                candidates.append((
                    objective(s),
                    model.bytes / len(a["keys"]),
                    config
                ))

    best = max(candidates, key=lambda a: a[0])

    compact = [
        c for c in candidates if c[1] <= 128
    ]

    compact = max(
        compact or candidates,
        key=lambda a: a[0]
    )

    hebb = max(
        [c for c in candidates if c[2][2] == "hebb"],
        key=lambda a: a[0]
    )

    print(
        f"{name:<9} best={best[2]} "
        f"score={best[0]:.1%} "
        f"bytes/item={best[1]:.1f}",
        flush=True
    )

    print(
        f"{name:<9} compact={compact[2]} "
        f"score={compact[0]:.1%} "
        f"bytes/item={compact[1]:.1f}",
        flush=True
    )

    return {
        "best": best[2],
        "compact": compact[2],
        "hebb": hebb[2]
    }


def evaluate(name, factory, t, encoder_bytes,
             seed, rows):

    start = time.perf_counter()
    model = factory(t["keys"])
    build = time.perf_counter() - start

    storage = model.bytes
    s, query_ms, update_ms = score(model, t)

    row = {
        "model": name,
        "seed": seed,
        "n": len(t["keys"]),
        "state_bytes": storage,
        "encoder_bytes": encoder_bytes,
        "bytes_per_item": storage / len(t["keys"]),
        "total_bytes_per_item": (
            storage + encoder_bytes
        ) / len(t["keys"]),
        "build_s": build,
        "query_ms": query_ms,
        "update_ms": update_ms
    }

    row.update(dict(zip(METRICS, s)))
    rows.append(row)

    print(
        f"{name:<23}" +
        " ".join(f"{v:6.1%}" for v in s[:6]) +
        f" {row['bytes_per_item']:8.1f} "
        f"{query_ms:8.3f}",
        flush=True
    )


def fixed_baselines(t, calibration, seed, rows):
    rng = np.random.default_rng(seed)

    evaluate("exact", Exact, t, 0, seed, rows)

    for kind in ("fp32", "int8"):
        evaluate(
            "dense-" + kind,
            lambda x: Index(x, kind),
            t, 0, seed, rows
        )

    mean = calibration.mean(0)
    _, _, v = np.linalg.svd(
        calibration - mean,
        full_matrices=False
    )

    p = v[:64].T.copy()

    reduced = transform(
        t, lambda x: normalize((x - mean) @ p)
    )

    evaluate(
        "pca64-int8",
        lambda x: Index(x, "int8"),
        reduced,
        p.nbytes + mean.nbytes,
        seed, rows
    )

    for bits in (64, 256):
        projection = rng.normal(
            size=(t["keys"].shape[1], bits)
        ).astype(np.float32)

        binary = transform(
            t,
            lambda x: np.packbits(
                x @ projection > 0, axis=1
            )
        )

        evaluate(
            f"lsh-{bits}",
            lambda x: Index(x, "bits"),
            binary, projection.nbytes,
            seed, rows
        )


def biological(t, es, configs, seed, rows):
    for name, e in es.items():
        encoded = transform(t, e.encode)
        width = e.w.shape[1]

        for k in (16, 32, 64, 128):
            a = crop(encoded, k)

            evaluate(
                f"{name}-index-{k}",
                lambda x: Index(x, "sparse", width),
                a, e.bytes, seed, rows
            )

        for label, config in configs[name].items():
            k, digits, rule = config
            a = crop(encoded, k)

            evaluate(
                f"{name}-plastic-{label}",
                lambda x: Plastic(
                    x, width, digits, rule
                ),
                a, e.bytes, seed, rows
            )


def summary(rows, sizes):
    for n in sizes:
        subset = [r for r in rows if r["n"] == n]
        names = sorted({r["model"] for r in subset})

        result = []

        for name in names:
            a = [
                r for r in subset
                if r["model"] == name
            ]

            row = {"model": name}

            for key in [
                *METRICS,
                "bytes_per_item",
                "total_bytes_per_item",
                "query_ms"
            ]:
                row[key] = np.mean([
                    r[key] for r in a
                ])

            result.append(row)

        result.sort(
            key=lambda r: r["semantic"],
            reverse=True
        )

        print(f"\nSUMMARY: {n:,} memories")
        print(
            "model                  "
            " clean  noisy    sem update intact"
            " state B  total B"
        )

        for r in result:
            print(
                f"{r['model']:<23}" +
                " ".join(
                    f"{r[k]:6.1%}" for k in [
                        "clean", "noisy", "semantic",
                        "updated", "untouched"
                    ]
                ) +
                f" {r['bytes_per_item']:8.1f}"
                f" {r['total_bytes_per_item']:8.1f}"
            )

        for field in (
            "bytes_per_item",
            "total_bytes_per_item"
        ):
            print(f"\nbudget frontier: {field}")

            for budget in (16, 64, 128, 256, 512, 2048):
                eligible = [
                    r for r in result
                    if r[field] <= budget
                ]

                if not eligible:
                    continue

                best = max(
                    eligible,
                    key=lambda r: r["semantic"]
                )

                print(
                    f"{budget:4} B/item: "
                    f"{best['model']:<23} "
                    f"semantic={best['semantic']:.1%} "
                    f"update={best['updated']:.1%}"
                )


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--sizes", type=int, nargs="+",
        default=[100, 1000, 5000, 10000]
    )

    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--queries", type=int, default=128)
    p.add_argument("--calibration", type=int, default=1024)

    args = p.parse_args()

    sizes = sorted(set(args.sizes))
    assert min(sizes) >= 10
    assert args.calibration >= 128
    assert args.queries >= 2
    assert args.seeds >= 1

    m = args.calibration

    keys, queries = data(max(sizes) + m)

    calibration = keys[:m]
    cq = queries[:m]

    keys = keys[m:]
    queries = queries[m:]

    from connectome import load

    pk, _, _, _ = load()

    pk = pk.astype(np.float32)
    width = pk.shape[1]

    es = encoders(pk, keys.shape[1], 100)

    ct = task(
        calibration, cq,
        args.queries, 300
    )

    print("\nCALIBRATION")

    configs = {}

    for name, e in es.items():
        configs[name] = tune(
            transform(ct, e.encode),
            width, name
        )

    rows = []

    for seed in range(args.seeds):
        rng = np.random.default_rng(9000 + seed)
        order = rng.permutation(len(keys))

        es = encoders(
            pk, keys.shape[1], 1000 + seed
        )

        for n in sizes:
            ids = order[:n]

            t = task(
                keys[ids], queries[ids],
                args.queries, 2000 + seed
            )

            print(
                f"\nSEED {seed + 1}/{args.seeds}"
                f" | {n:,} MEMORIES"
            )

            print(
                "model                   "
                " clean  noisy    sem update  u-sem intact"
                "   B/item       ms"
            )

            fixed_baselines(
                t, calibration, seed, rows
            )

            biological(
                t, es, configs, seed, rows
            )

            with open(
                "results10.csv", "w", newline=""
            ) as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(rows[0])
                )
                writer.writeheader()
                writer.writerows(rows)

    summary(rows, sizes)

    print("\nsaved results10.csv")


if __name__ == "__main__":
    main()
