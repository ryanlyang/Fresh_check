"""Fixed-checkpoint, paired development uncertainty and comparisons for the screen."""

import math
import time

import numpy as np

from .artifacts import atomic, receipt, verified
from .evaluate import read_scores
from .restart import finished
from .spec import CLASS_NAMES, ROWS, STUDENTS, TEACHERS, require

EFF = {c: ((0.99,) if c == 5 else (0.995,) if c == 9 else (0.5, 0.3)) for c in range(1, 10)}
CONTRASTS = tuple((i, i[0] + "0") for i in STUDENTS if i[1] != "0") + (
    ("P1", "P2"),
    ("P1", "P3"),
    ("P2", "P3"),
    ("L2", "L1"),
    ("L2", "L4"),
    ("L1", "L4"),
    ("L3", "L1"),
    ("L3", "L2"),
    ("L5", "L4"),
    ("L5", "L2"),
)


def weights(n, b, c):
    gen = np.random.Generator(np.random.PCG64([101, b, c, 29]))
    return np.bincount(gen.integers(0, n, n), minlength=n).astype(np.int32)


def sorted_scores(z, rows):
    # Only two class slices needed at a time. Preserve canonical row order within each.
    result = {}
    for c in EFF:

        def score(indices, c=c):
            return z[indices, c].astype("f8") - z[indices, 0].astype("f8")

        sig, bg = score(rows[c]), score(rows[0])
        si, bi = np.argsort(-sig).astype("i4"), np.argsort(bg).astype("i4")
        result[c] = (sig[si], si, bg[bi], bi)
    return result


def survivors(prepared, s, q, fractions):
    """Descending signal order and inclusive ties. The same QCD weights serve every cut."""
    signal, si, background, bi = prepared
    cum = np.cumsum(s[si], dtype=np.int32)
    for f in fractions:
        index = np.searchsorted(cum, math.ceil(f * len(s)))
        first = np.searchsorted(background, signal[index], side="left")
        yield int(q[bi[first:]].sum())


def interval(values, observed, conditional=False):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    allowed = observed is not None and len(finite) >= math.ceil(0.95 * len(values))
    return dict(
        observed=observed,
        finite=len(finite),
        censored=len(values) - len(finite),
        conditional_on_finite=bool(conditional and allowed),
        percentile_95=np.percentile(finite, [2.5, 97.5]).tolist() if allowed else None,
    )


def ratio(candidate, baseline):
    return 100 * (baseline / candidate - 1) if candidate and baseline else None


def paired(correct, orders, metrics, y, repetitions, start=0):
    rows = [np.flatnonzero(y == i) for i in range(10)]
    truth = {i: np.stack([correct[m][idx] for m in STUDENTS]) for i, idx in enumerate(rows)}
    gains = np.empty((repetitions, len(STUDENTS)), dtype=np.float64)
    cuts = {(i, c, f): np.empty(repetitions, dtype="i4") for i in STUDENTS for c in EFF for f in EFF[c]}
    for b in range(repetitions):
        q = weights(len(rows[0]), start + b, 0)
        n = truth[0] @ q
        for c, fractions in EFF.items():
            w = weights(len(rows[c]), start + b, c)
            n += truth[c] @ w
            for i in STUDENTS:
                for f, count in zip(fractions, survivors(orders[i][c], w, q, fractions), strict=True):
                    cuts[i, c, f][b] = count
        gains[b] = 100.0 * n / len(y)
    return gains, cuts


def comparisons(correct, metrics, y, gains, cuts):
    acc = {m: metrics[m]["accuracy"] * 100 for m in STUDENTS}
    samples = dict(zip(STUDENTS, gains.T, strict=True))
    pairs = {}
    for a, b in CONTRASTS:
        fix, regress = correct[a] & ~correct[b], correct[b] & ~correct[a]
        delta = 100.0 * (int(fix.sum()) - int(regress.sum())) / len(y)
        require(abs(delta - (acc[a] - acc[b])) < 1e-9, "Unpaired accuracy")
        changes = {}
        for c, fs in EFF.items():
            name = CLASS_NAMES[c]
            for f in fs:
                va, vb = cuts[a, c, f], cuts[b, c, f]
                ratios = np.full(len(va), np.nan)
                ok = (va > 0) & (vb > 0)
                ratios[ok] = 100 * (vb[ok] / va[ok] - 1)
                ka, kb = [metrics[i]["qcd_rejection"][name][str(f)]["qcd_accepted"] for i in (a, b)]
                changes[f"{name}@{f}"] = dict(
                    candidate_qcd=ka,
                    baseline_qcd=kb,
                    delta_qcd=interval(va - vb, ka - kb),
                    relative_rejection_pct=interval(ratios, ratio(ka, kb), conditional=True),
                )
        pairs[f"{a}-{b}"] = dict(
            accuracy_pp=interval(samples[a] - samples[b], delta),
            fixes=int(fix.sum()),
            regressions=int(regress.sum()),
            by_class={
                name: dict(fixes=int(fix[y == c].sum()), regressions=int(regress[y == c].sum()))
                for c, name in enumerate(CLASS_NAMES)
            },
            rejection=changes,
        )
    cross = {}
    for mixture, u, v in (("L3", "L1", "L2"), ("L5", "L4", "L2")):
        cross[mixture + "-max(" + u + "," + v + ")"] = interval(
            samples[mixture] - np.maximum(samples[u], samples[v]), acc[mixture] - max(acc[u], acc[v])
        )

    def transfer(values):
        return (values["L2"] - values["L0"]) - (values["P1"] - values["P0"])

    cross["(L2-L0)-(P1-P0)"] = interval(transfer(samples), transfer(acc))
    primary = pairs["P1-P0"]["accuracy_pp"]
    decision = (
        "No primary accuracy improvement at this seed."
        if primary["observed"] <= 0
        else "Candidate for independent-seed confirmation."
        if primary["percentile_95"][0] > 0
        else "Positive point estimate with unresolved validation sampling uncertainty."
    )
    return dict(contrasts=pairs, cross_contrasts_pp=cross, primary="P1-P0", decision=decision)


def write_summary(path, study):
    """Readable summary of every fit, including the direction of rejection changes."""

    def fmt(value, places=4):
        return "censored" if value is None else f"{value:.{places}f}"

    lines = [
        "# JetClass development results",
        "",
        study["decision"],
        "",
        study["interpretation"],
        "",
        f"Each full validation pass used {study['events']:,} jets. The paired intervals use "
        f"{study['bootstrap']['draws']:,} draws. The primary comparison is P1 minus P0.",
        "",
        "## Selected checkpoints",
        "",
        "| Fit | Role | Check | Stream accuracy (%) | Full accuracy (%) | CE | OVO AUC | OVR AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ROWS:
        m = study["metrics"][name]
        p = study["fits"][name]
        w = p["winner"]
        role = "teacher" if p["teacher"] else "student"
        lines.append(
            f"| {name} | {role} | {w} | {100 * p['checks'][w - 1]['accuracy']:.4f} | "
            f"{100 * m['accuracy']:.4f} | {m['ce']:.6f} | {m['macro_auc_ovo']:.6f} | "
            f"{m['macro_auc_ovr']:.6f} |"
        )
    lines += [
        "",
        "## Paired changes",
        "",
        "Differences are in percentage points. Each row subtracts "
        "the second model from the first. All comparisons beyond P1 minus P0 are secondary.",
        "",
        "| Pair | Accuracy change | 95% interval | Fixes | Regressions |",
        "|---|---:|---|---:|---:|",
    ]
    for pair, values in study["contrasts"].items():
        a = values["accuracy_pp"]
        lo, hi = a["percentile_95"]
        lines.append(
            f"| {pair} | {a['observed']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | "
            f"{values['fixes']:,} | {values['regressions']:,} |"
        )
    lines += [
        "",
        "## QCD survivors at each signal efficiency",
        "",
        "Fewer accepted QCD jets is better. Relative rejection intervals are conditional on finite "
        "draws. A zero survivor count censors the ratio. See study.json for thresholds, achieved "
        "efficiencies, censoring counts, class breakdowns and all selection checks.",
    ]
    for pair, values in study["contrasts"].items():
        lines += [
            "",
            "### " + pair,
            "",
            "| Cut | First | Second | Rejection change (%) | 95% interval |",
            "|---|---:|---:|---:|---|",
        ]
        for cut, entry in values["rejection"].items():
            delta = entry["relative_rejection_pct"]
            ci = delta["percentile_95"]
            bounds = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "suppressed"
            lines.append(
                f"| {cut} | {entry['candidate_qcd']} | {entry['baseline_qcd']} | "
                f"{fmt(delta['observed'], 3)} | {bounds} |"
            )
    with atomic(path) as f:
        f.write(("\n".join(lines) + "\n").encode())


def report(store, inv, repetitions=2000, stop=lambda: False):
    item = inv["splits"]["val"]
    if store.home.name == "production":
        require(repetitions == 2000 and item["events"] == 5_000_000, "Invalid production analysis")
    out = store.home / "reports"
    start = time.perf_counter()
    correct, orders, points, proofs, missing = {}, {}, {}, {}, {}
    y = None
    for name in ROWS:
        path = store.home / "evaluation" / name / "result.json"
        if not path.exists():
            missing[name] = "Awaiting verified finite validation"
            continue
        fit = finished(store, name)
        result = verified(
            path,
            campaign=store.identity,
            name=name,
            val=item["identity"],
            selected=fit["selected"]["sha256"],
        )
        labels, z = read_scores(store, item, name, result["selected"], result["files"])
        if y is None:
            y = labels
        require(np.array_equal(y, labels), "Truth misalignment")
        points[name] = result["metrics"]
        proofs[name] = dict(
            teacher=name in TEACHERS,
            winner=fit["winner"],
            checks=fit["checks"],
            hash=result["digest"],
            replay=result["replay"],
            inference_s=result["inference_s"],
            train_s=fit["train_s"],
            restore_s=fit["restore_s"],
            traces=fit["traces"],
        )
        if name in STUDENTS:
            correct[name] = z.argmax(1) == y
            orders[name] = sorted_scores(z, [np.flatnonzero(y == i) for i in range(10)])
    if missing:
        receipt(out / "incomplete.json", dict(missing=missing, verified=list(points)))
        raise ValueError("Missing results: " + str(missing))
    for name in STUDENTS:
        peer = name[0] + "0"
        require(
            finished(store, name)["initial"] == finished(store, peer)["initial"],
            "Unmatched initial state",
        )
        for field in ("training_order", "stream"):
            require(
                [i[field] for i in proofs[name]["checks"]]
                == [i[field] for i in proofs[peer]["checks"]],
                "Unpaired stream",
            )
    # Journal small, deterministic blocks so a wall-time limit does not lose 2,000 draws.
    from .spec import digest

    binding = digest([store.identity, repetitions, [p["hash"] for p in proofs.values()]])
    chunks = []
    for first in range(0, repetitions, 25):
        if stop():
            raise InterruptedError("Analysis checkpointed")
        path = out / f"draws-{first:04d}.json"
        if not path.exists():
            acc, counts = paired(correct, orders, points, y, min(25, repetitions - first), first)
            receipt(
                path,
                dict(
                    binding=binding,
                    start=first,
                    acc=acc.tolist(),
                    counts=[[list(k), v.tolist()] for k, v in counts.items()],
                ),
            )
        chunk = verified(path, binding=binding, start=first)
        chunks.append((np.asarray(chunk["acc"]), {tuple(k): np.asarray(v) for k, v in chunk["counts"]}))
    gains = np.concatenate([a for a, _ in chunks])
    cuts = {k: np.concatenate([v[k] for _, v in chunks]) for k in chunks[0][1]}
    require(len(gains) == repetitions, "Incomplete paired draws")
    results = comparisons(correct, points, y, gains, cuts)
    study = receipt(
        out / "study.json",
        dict(
            campaign=store.identity,
            events=len(y),
            classes=CLASS_NAMES,
            students=list(STUDENTS),
            teachers=list(TEACHERS),
            metrics=points,
            fits=proofs,
            bootstrap=dict(
                draws=repetitions, method="PCG64 [101,b,c,29], paired by class, inclusive ties"
            ),
            interpretation="Fixed selected checkpoints on overlapping development validation. "
            "Intervals exclude training and selection variation. Report every class and row.",
            elapsed_s=time.perf_counter() - start,
            **results,
        ),
    )
    write_summary(out / "study.md", study)
    return study
