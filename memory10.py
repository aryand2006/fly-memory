
import hashlib
import numpy as np


def normalize(x):
    return x / np.linalg.norm(
        x, axis=1, keepdims=True
    ).clip(min=1e-8)


def rewire(w, seed):
    rng = np.random.default_rng(seed)
    i, j = np.nonzero(w)
    values = w[i, j].copy()
    occupied = w > 0

    for _ in range(12 * len(i)):
        a, b = rng.integers(len(i), size=2)
        u, v = i[a], i[b]
        x, y = j[a], j[b]

        if u == v or x == y:
            continue
        if occupied[v, x] or occupied[u, y]:
            continue

        occupied[u, x] = False
        occupied[v, y] = False
        occupied[v, x] = True
        occupied[u, y] = True

        i[a], i[b] = v, u

    out = np.zeros_like(w)
    out[i, j] = values

    assert np.array_equal(
        (out > 0).sum(0), (w > 0).sum(0)
    )
    assert np.array_equal(
        (out > 0).sum(1), (w > 0).sum(1)
    )
    return out


def flyhash(w, seed):
    rng = np.random.default_rng(seed)
    fan = max(1, round((w > 0).sum() / w.shape[1]))
    out = np.zeros_like(w)

    for j in range(w.shape[1]):
        ids = rng.choice(w.shape[0], fan, replace=False)
        out[ids, j] = 1 / fan

    return out


class FlyEncoder:
    def __init__(self, w, adapter):
        self.w = w
        self.adapter = adapter

    @property
    def bytes(self):
        return self.w.nbytes + self.adapter.nbytes

    def encode(self, x, k=128):
        result = []

        for i in range(0, len(x), 512):
            p = np.maximum(x[i:i+512] @ self.adapter, 0)
            z = p @ self.w

            ids = np.argpartition(z, -k, axis=1)[:, -k:]
            scores = np.take_along_axis(z, ids, axis=1)
            order = np.argsort(-scores, axis=1)

            result.append(
                np.take_along_axis(ids, order, axis=1)
                .astype(np.uint16)
            )

        return np.concatenate(result)


def encoders(pk, dim, seed):
    rng = np.random.default_rng(seed)

    adapter = rng.normal(
        size=(dim, pk.shape[0])
    ).astype(np.float32)

    adapter /= np.linalg.norm(
        adapter, axis=0, keepdims=True
    ).clip(min=1e-8)

    return {
        "real": FlyEncoder(pk, adapter),
        "rewired": FlyEncoder(
            rewire(pk, seed + 1), adapter
        ),
        "flyhash": FlyEncoder(
            flyhash(pk, seed + 2), adapter
        )
    }


def hashes(x):
    return np.array([
        int.from_bytes(
            hashlib.blake2b(
                row.tobytes(), digest_size=8
            ).digest(), "little"
        )
        for row in x
    ], dtype=np.uint64)


class Exact:
    def __init__(self, x):
        h = hashes(x)
        order = np.argsort(h)
        self.h = h[order]
        self.v = order.astype(np.int32)

    @property
    def bytes(self):
        return self.h.nbytes + self.v.nbytes

    def predict(self, x):
        h = hashes(x)
        i = np.searchsorted(self.h, h)
        i = i.clip(max=len(self.h)-1)
        return np.where(self.h[i] == h, self.v[i], -1)

    def update(self, slots, x, values):
        i = np.searchsorted(self.h, hashes(x))
        self.v[i] = values


BITS = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None],
    axis=1
).sum(1).astype(np.uint8)


class Index:
    def __init__(self, x, kind, width=0):
        self.kind = kind
        self.width = width
        self.v = np.arange(len(x), dtype=np.int32)

        if kind == "fp32":
            self.x = x.astype(np.float32)

        elif kind == "int8":
            scale = np.max(
                np.abs(x), axis=1
            ).clip(min=1e-8) / 127

            self.x = np.round(
                x / scale[:, None]
            ).clip(-127, 127).astype(np.int8)

            self.scale = scale.astype(np.float16)

        else:
            self.x = x.copy()

    @property
    def bytes(self):
        return (
            self.x.nbytes + self.v.nbytes +
            getattr(self, "scale", np.array([])).nbytes
        )

    def predict(self, q):
        if self.kind in ("fp32", "int8"):
            bank = self.x.astype(np.float32, copy=False)

            if self.kind == "int8":
                bank = normalize(
                    bank * self.scale.astype(np.float32)[:, None]
                )

            result = []

            for i in range(0, len(q), 32):
                score = q[i:i+32] @ bank.T
                result.append(self.v[score.argmax(1)])

            return np.concatenate(result)

        result = []

        for row in q:
            if self.kind == "bits":
                distance = BITS[
                    np.bitwise_xor(self.x, row)
                ].sum(1)

                j = distance.argmin()

            else:
                active = np.zeros(self.width, dtype=bool)
                active[row] = True

                j = active[self.x].sum(1).argmax()

            result.append(self.v[j])

        return np.array(result)

    def update(self, slots, x, values):
        self.v[slots] = values


class Plastic:
    def __init__(self, x, width, digits, rule):
        self.n = len(x)
        self.digits = digits
        self.rule = rule

        self.base = max(
            2, int(np.ceil(self.n ** (1 / digits)))
        )

        while self.base ** digits < self.n:
            self.base += 1

        self.powers = self.base ** np.arange(
            digits, dtype=np.int64
        )

        self.w = np.zeros(
            (width, digits, self.base),
            dtype=np.float16
        )

        self.update(
            None, x, np.arange(self.n)
        )

    @property
    def bytes(self):
        return self.w.nbytes + self.powers.nbytes

    def logits(self, ids):
        return self.w[ids].sum(
            axis=0, dtype=np.float32
        ) / len(ids)

    def write(self, ids, value):
        target = (value // self.powers) % self.base
        d = np.arange(self.digits)

        if self.rule == "hebb":
            self.w[
                ids[:, None], d[None, :], target[None, :]
            ] += 1

        else:
            score = self.logits(ids)
            correct = score[d, target].copy()
            score[d, target] = -np.inf

            rival = score.argmax(1)
            gap = correct - score[d, rival]

            step = np.clip(
                (1 - gap) / 2, 0, 2
            ).astype(np.float16)

            self.w[
                ids[:, None], d[None, :], target[None, :]
            ] += step

            self.w[
                ids[:, None], d[None, :], rival[None, :]
            ] -= step

    def predict(self, x):
        result = []

        for ids in x:
            digits = self.logits(ids).argmax(1)
            value = int(digits @ self.powers)

            result.append(
                value if value < self.n else -1
            )

        return np.array(result)

    def update(self, slots, x, values):
        for ids, value in zip(x, values):
            self.write(ids, int(value))
