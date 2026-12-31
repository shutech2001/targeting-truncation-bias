import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, logit, ndtri, roots_legendre

type Array = NDArray[np.float64]
type Mask = NDArray[np.bool_]
type Counts = NDArray[np.int64]
type Tables = dict[str, Array]

SEED = 42
Z = ndtri(0.975)


def arms(p: Array) -> Array:
    return np.stack((p, 1 - p), axis=-1)


def logistic(
    x: Array, events: Array | Counts | Mask, trials: Counts | float = 1.0, ridge: float = 0
) -> Array:
    """Binomial Newton fit, batched over replicates for the eight-stratum design."""
    beta = np.zeros((*events.shape[:-1], x.shape[1]))
    penalty = ridge * np.eye(x.shape[1])
    for _ in range(40):
        p = expit(beta @ x.T)
        score = (events - trials * p) @ x - ridge * beta
        if np.max(np.abs(score)) < 1e-8:
            return beta
        w = trials * p * (1 - p)
        info = x.T @ (w[..., None] * x) + penalty
        beta += np.linalg.solve(info, score[..., None])[..., 0]
    raise ArithmeticError("Logistic fit did not converge")


def target(eta: Array, h: Array, weights: Array, total: Array) -> Array:
    """Solve the joint score along the last axis, keeping Newton steps bracketed."""
    t = np.zeros_like(total)
    lo, hi = t - 80, t + 80
    tol = 1e-13 * weights.sum(axis=-1, keepdims=True)
    wh = weights * h
    for _ in range(60):
        f = expit(eta + t * h)
        score = total - np.vecdot(weights, f)[..., None]
        done = abs(score) <= tol
        if done.all():
            return t
        hi = np.where(score < 0, t, hi)
        lo = np.where(score > 0, t, lo)
        curvature = np.vecdot(wh, f * (1 - f))[..., None]
        step = t + score / np.maximum(curvature, 1e-200)
        step = np.where((step > lo) & (step < hi), step, (lo + hi) / 2)
        t = np.where(done, t, step)
    raise ArithmeticError("Joint score did not converge")


def binary_estimates(
    counts: Array | Counts, events: Array | Counts, initial: Array, inv: Array
) -> Array:
    """Augmentation, weighted intercept, then clever covariate, in manuscript order."""
    nx = counts.sum(axis=2, keepdims=True)
    weights = (counts * inv).reshape(len(counts), -1)
    total = (events * inv).sum(axis=(1, 2))[:, None]
    eta = logit(np.broadcast_to(initial, counts.shape)).reshape(weights.shape)
    base = (nx * initial + inv * (events - counts * initial)).sum(axis=(1, 2))
    estimates: list[Array] = [base]
    for h in (np.ones_like(weights), inv.reshape(weights.shape)):
        t = target(eta, h, weights, total)
        f = expit(eta + t * h).reshape(counts.shape)
        estimates.append((nx * f).sum(axis=(1, 2)))
    size: Array = nx.sum(axis=(1, 2), dtype=float)
    return np.asarray(estimates, dtype=np.float64) / size - 1


def binary_tables(reps: int) -> Tables:
    """Tables 1 and S.1. Use common uniforms for both signs of gamma."""
    rng = np.random.default_rng(SEED)
    x = np.array(list(product((0.0, 1.0), repeat=3)))
    design = np.column_stack((np.ones(8), x))
    p = arms(expit(x @ [1.5, 4.5, -3.0]))
    risks = {gamma: arms(expit((x - 0.5) @ [1, 1.5, gamma])) for gamma in (-2, 2)}
    low, high = np.sort(list(risks.values()), axis=0)
    counts = rng.multinomial(5000, p.ravel() / 8, size=2 * reps).reshape(-1, 8, 2)
    draws = rng.multinomial(counts, np.stack((low, high - low, 1 - high), axis=-1))
    beta = logistic(design, counts[..., 0], counts.sum(axis=2), ridge=0.01)
    # The first and second blocks of reps rows are each other's training folds.
    fitted = np.roll(arms(expit(beta @ design.T)), reps, axis=0)
    totals = counts.sum(axis=1) + 1
    main, population = [], []
    for upper in (1.0, 0.95):
        inv = 1 / np.clip(fitted, 0.05, upper)
        pop_inv = 1 / np.clip(p, 0.05, upper)
        columns: list[Array] = []
        for gamma, q in risks.items():
            events = draws[..., 0] + draws[..., 1] * (q > low)
            initial = (events.sum(axis=1) + 0.5) / totals
            initial = np.roll(initial, reps, axis=0)[:, None, :]
            estimates = binary_estimates(counts, events, initial, inv)
            paired = estimates.reshape(3, 2, reps).mean(axis=1)
            columns.extend((paired.mean(axis=1), np.sqrt((paired**2).mean(axis=1))))

            intercept = (p * q).sum(axis=0) / p.sum(axis=0)
            limits = binary_estimates(
                p[None], (p * q)[None], intercept[None, None], pop_inv[None]
            ).ravel()
            score = (p * pop_inv * (intercept - q)).sum() / 8
            stats = np.array([limits[0], score, *(limits[1:] - limits[0])])
            population.append([gamma, *(100 * stats)])
        main.append(np.column_stack(columns))
    return {"table1": 100 * np.vstack(main), "tableS1": np.array(population)}


def logistic_sample(n: int, gamma: int, j: int) -> Array:
    rng = np.random.default_rng([SEED, n, gamma, j])
    x1, x2 = rng.uniform(-1, 1, size=(2, n))
    x = np.column_stack((np.ones(n), x1, x2))
    a = rng.random(n) < expit(gamma * x1 + x2)
    p = expit(np.where(a, 0.5 + x1 + x2, -0.5 + x1 - 0.5 * x2))
    y = (rng.random(n) < p) == a
    arm = np.column_stack((a, ~a))
    obs = (np.arange(n), (~a).astype(int))
    halves = np.split(np.arange(n), 2)

    def fit(train: NDArray[np.intp], test: NDArray[np.intp]) -> Array:
        coefs = [logistic(x[train], a[train])]
        for flag in arm.T:
            ids = train[flag[train]]
            coefs.append(logistic(x[ids], y[ids]))
        return x[test] @ np.array(coefs).T

    def analyse(pred: Array, full: bool = False) -> list[tuple[float, float, float]]:
        inv = 1 / arms(np.clip(expit(pred[:, 0]), 0.05, 0.95))
        w = inv[obs]
        eta = pred[:, 1:]
        q = expit(eta)
        v = q * (1 - q)
        mu = q[:, 0] + q[:, 1] - 1
        residual = w * (y - q[obs])
        observed = eta[obs]
        events = w * y
        # Pool the two empirical derivatives, also for fold-specific targeting.
        adj = np.zeros((n, 2))
        for d in (0, 1):
            vi = arm[:, d] * v[:, d]
            info = x.T @ (vi[:, None] * x)
            deriv = x.T @ np.column_stack((v[:, d], vi * inv[:, d]))
            eps = arm[:, d] * (y - q[:, d])
            adj += eps[:, None] * (x @ np.linalg.solve(info, deriv))

        def corrected(c: float) -> float:
            influence = mu + adj[:, 0] + c * (residual - adj[:, 1])
            return float(influence.std() / np.sqrt(n))

        def update(h: Array, folds: int = 1) -> tuple[float, float, float]:
            total = events.reshape(folds, -1).sum(axis=1, keepdims=True)
            t = target(
                observed.reshape(folds, -1), h[obs].reshape(folds, -1), w.reshape(folds, -1), total
            )
            if folds > 1:
                t = np.repeat(t, n // folds, axis=0)
            f = expit(eta + t * h)
            updated = f[:, 0] + f[:, 1] - 1
            z = updated + w * (y - f[obs])
            c = (h * v).sum() / (h * v * arm * inv).sum()
            return updated.mean(), z.std() / np.sqrt(n), corrected(c)

        if full:
            return [update(inv)]
        rows = []
        if n == 4000:
            z = mu + residual
            rows.extend([(z.mean(), z.std() / np.sqrt(n), corrected(1)), update(np.ones_like(q))])
        rows.append(update(inv))
        if gamma == 5:
            rows.append(update(inv, 2))
        return rows

    cross = np.vstack([fit(halves[1 - k], halves[k]) for k in (0, 1)])
    results = analyse(cross)
    if gamma == 5:
        results.extend(analyse(fit(obs[0], obs[0]), full=True))
    return np.array(results)


def logistic_tables(reps: int, pool: ProcessPoolExecutor) -> Tables:
    """Tables 2 and S.2 share the pooled clever-covariate fit for gamma=5, n=4000."""
    x, w = roots_legendre(64)
    mu = expit(0.5 + x[:, None] + x) + expit(0.5 - x[:, None] + 0.5 * x) - 1
    truth = w @ mu @ w / 4

    def run(n: int, gamma: int) -> Array:
        samples = pool.map(partial(logistic_sample, n, gamma), range(reps), chunksize=10)
        est, usual, corrected = np.array(list(samples)).T
        se = np.stack((usual, corrected))
        coverage = np.abs(est - truth) <= Z * se
        stats: Array = np.column_stack((est.std(axis=1, ddof=1), *se.mean(2), *coverage.mean(2)))
        return 100 * stats

    shared = run(4000, 5)
    main = np.vstack((run(4000, 3), shared[:3]))
    # Reverse the last three rows to give full, fold-specific, pooled.
    fits = np.vstack((run(1000, 5)[::-1], shared[-3:][::-1]))
    return {
        "table2": np.column_stack((np.repeat([3, 5], 3), main)),
        "tableS2": np.column_stack((np.repeat([1000, 4000], 3), fits)),
    }


def box_risk(x: Array, y: Mask, test: Array, bandwidth: float) -> Array:
    """Exact closed-box means. Intersect two sorted ranges as packed bit sets."""
    words = (len(x) + 63) // 64
    mask = np.full((len(test), words), np.iinfo(np.uint64).max, dtype=np.uint64)
    prefix = np.empty((len(x) + 1, words), dtype=np.uint64)
    for column, query in zip(x.T, test.T, strict=True):
        order = column.argsort()
        sorted_x = column[order]
        lo = np.searchsorted(sorted_x, query - bandwidth)
        hi = np.searchsorted(sorted_x, query + bandwidth, side="right")
        prefix.fill(0)
        bits = np.uint64(1) << (order % 64).astype(np.uint64)
        prefix[1 + np.arange(len(x)), order // 64] = bits
        np.bitwise_or.accumulate(prefix, axis=0, out=prefix)
        mask &= prefix[hi] ^ prefix[lo]
    success = np.zeros(words, dtype="<u8")
    packed = np.packbits(y, bitorder="little")
    success.view(np.uint8)[: len(packed)] = packed
    sizes = np.bitwise_count(mask).sum(axis=1)
    hits = np.bitwise_count(mask & success).sum(axis=1)
    risk = np.full(len(test), 0.5)
    np.divide(hits, sizes, out=risk, where=sizes > 0)
    return risk


def smooth(x: Array) -> Array:
    z = np.clip(x, 0, 1)
    return z * z * (3 - 2 * z)


def kernel_sample(n: int, j: int) -> Array:
    rng = np.random.default_rng([SEED, 3, n, j])
    x = rng.random((n, 2))
    rise = smooth(10 * (x[:, 0] - 0.6))
    g = np.sqrt(x[:, 0]) * (0.1 + 0.8 * rise)
    q1 = 0.24 + 0.70 * rise + 0.02 * smooth(x).sum(axis=1)
    a = rng.random(n) < g
    y = rng.random(n) < np.where(a, q1, 0.3)
    m = n // 2
    bins = int(np.ceil(m**0.4))
    group = (x[:, 0] * bins).astype(int)
    thresholds = (0.065 * (16000 / n) ** 0.1, 5 / (np.sqrt(n) * np.log(n)))
    halves = np.split(np.arange(n), 2)
    folds = []
    for train, test in (halves, halves[::-1]):
        treated, controls = train[a[train]], train[~a[train]]
        risk = box_risk(x[treated], y[treated], x[test], m ** (-1 / 6))
        q0 = y[controls].mean() if len(controls) else 0.5
        bound = 1 / (m + 2)
        q = np.clip(np.column_stack((risk, np.full(m, q0))), bound, 1 - bound)
        sizes = np.bincount(group[train], minlength=bins)
        events = np.bincount(group[treated], minlength=bins)
        hist = np.divide(events, sizes, out=np.full(bins, 0.5), where=sizes > 0)

        eta = logit(q)
        obs = (np.arange(m), (~a[test]).astype(int))
        observed = eta[obs]
        response = y[test]
        probabilities = arms(g[test]), arms(hist[group[test]])
        rows = []
        for tau in thresholds:
            for prop in probabilities:
                inv = 1 / np.maximum(prop, tau)
                w = inv[obs]
                total = (w * response).sum(keepdims=True)
                weighted = target(observed, np.ones_like(w), w, total)
                clever = target(observed, w, w, total)
                for f in (q, expit(eta + weighted), expit(eta + clever * inv)):
                    z = f[:, 0] + f[:, 1] - 1 + w * (response - f[obs])
                    rows.append((z.mean(), z @ z / m, np.max(abs(f - q))))
        folds.append(rows)
    results = np.asarray(folds)
    result: Array = results.mean(axis=0)
    result[:, 2] = results[:, :, 2].max(axis=0)
    return result


def kernel_tables(reps: int, pool: ProcessPoolExecutor) -> Tables:
    """Table S.3. Each panel contains three sample sizes and three estimators."""
    panels = []
    for n in (1000, 4000, 16000):
        samples = pool.map(partial(kernel_sample, n), range(reps), chunksize=5)
        est, second, maximum = np.array(list(samples)).T
        error = est + 0.195
        se = np.sqrt((second - est**2) / n)
        coverage = np.abs(error) <= Z * se
        stats = np.column_stack(
            (
                error.mean(1),
                est.std(axis=1, ddof=1),
                se.mean(1),
                np.sqrt((error**2).mean(1)),
                coverage.mean(1),
            )
        )
        largest = maximum.mean(1)
        largest[::3] = np.nan
        rows = np.column_stack((np.full(12, n), 100 * stats, largest))
        panels.append(rows.reshape(4, 3, 7))
    return {"tableS3": np.concatenate(panels, axis=1).reshape(-1, 7)}


def write_tables(directory: Path, tables: Tables) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in sorted(tables.items()):
        lines = []
        for row in rows:
            fields = [f"{value:.2f}" for value in row]
            if name != "table1":
                fields[0] = str(int(row[0]))
            if name == "tableS3":
                fields[-1] = "" if np.isnan(row[-1]) else f"{row[-1]:.3f}"
            lines.append(",".join(fields))
        content = "\n".join(lines) + "\n"
        (directory / f"{name}.csv").write_text(content, encoding="utf-8")
        print(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", "binary", "logistic", "kernel"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    tables: Tables = {}
    if args.study in ("all", "binary"):
        tables.update(binary_tables(5000))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.study in ("all", "logistic"):
            tables.update(logistic_tables(2500, pool))
        if args.study in ("all", "kernel"):
            tables.update(kernel_tables(2000, pool))
    write_tables(args.out, tables)


if __name__ == "__main__":
    main()
