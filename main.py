#!/usr/bin/env python3
"""Undervisited Radar: ridge gain forecaster + platform-drift list policy.

Reads one snapshot (games with 14 daily visits) and ranks the eligible
games (visits < 25000) most likely to pass 100k total visits in 30 days.

Model: ridge regression (l2 = 3.0) on log1p(30-day gain), 21 features,
fitted offline on the 12 public practice snapshots. A platform-drift
statistic (median per-game recent log-level change across eligible games)
chooses the list policy: a falling platform means an empty week, a rising
one a viral week, the middle a normal or quiet week.
"""
import json
import math
import os
import sys

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json")

ELIGIBLE_MAX = 25000
GATE_TOTAL = 80000
COUNT_CAP_TOTAL = 50000
DRIFT_EMPTY = -0.005
DRIFT_VIRAL = 0.20
DRIFT_NORMAL = 0.05


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _log1p(x):
    return math.log1p(x) if x > 0 else 0.0


def _linfit(xs, ys):
    """Least-squares y ~ a + b*x; returns (slope, residual rmse)."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = _mean(xs)
    my = _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    r = math.sqrt(_mean([(y - (a + b * x)) ** 2 for x, y in zip(xs, ys)]))
    return b, r


def features(g):
    """21 features for one game record, in fixed order."""
    d = [float(v) for v in g.get("daily_visits", [])] or [0.0]
    visits = float(g.get("visits", 0))
    favs = float(g.get("favorites", 0))
    sess = float(g.get("avg_session_min", 0))
    age = max(int(g.get("days_since_release", 1)), 1)
    n = len(d)
    last1 = d[-1]
    last3 = d[-3:]
    last7 = d[-7:]
    first7 = d[:7]
    m3 = _mean(last3)
    m7 = _mean(last7)
    m14 = _mean(d)
    mx = max(d)
    tot = sum(d)
    xs = list(range(n))
    ys = [math.log1p(v) for v in d]
    slope14, _ = _linfit(xs, ys)
    active = d[-min(n, age):] if age < n else d
    slope, resid = _linfit(list(range(len(active))),
                           [math.log1p(v) for v in active])
    recent = d[-4:]
    rslope, _ = _linfit(list(range(len(recent))),
                        [math.log1p(v) for v in recent])
    first_week = _mean(first7)
    launch_start = max(0, n - age)
    launch = _mean(d[launch_start:launch_start + 2])
    ranked7 = sorted(last7)
    second7 = ranked7[-2] if len(ranked7) >= 2 else ranked7[-1]
    mx3 = max(last3)
    consistency = m3 / mx3 if mx3 > 0 else 0.0
    intercept = _mean(ys) - slope14 * _mean(xs)
    trend_dev = math.log1p(m3) - (intercept + slope14 * (n - 1))
    return [
        _log1p(visits),
        _log1p(favs),
        favs / visits if visits > 0 else 0.0,
        sess,
        _log1p(age),
        _log1p(last1),
        _log1p(m3),
        _log1p(m7),
        _log1p(m14),
        _log1p(mx),
        mx / tot if tot > 0 else 0.0,
        slope,
        resid,
        m3 / m7 if m7 > 0 else 0.0,
        m7 / first_week if first_week > 0 else 0.0,
        last1 / m3 if m3 > 0 else 0.0,
        rslope,
        _log1p(launch),
        _log1p(second7),
        consistency,
        trend_dev,
    ]


def platform_drift(snapshot):
    """Median per-game recent log-level change over eligible games."""
    changes = []
    for g in snapshot.get("games", []):
        if float(g.get("visits", 0)) >= ELIGIBLE_MAX:
            continue
        d = [float(v) for v in g.get("daily_visits", [])]
        if len(d) < 4:
            continue
        recent = _mean([math.log1p(v) for v in d[-3:]])
        prior = d[max(0, len(d) - 10):len(d) - 3]
        if not prior:
            continue
        base = _mean([math.log1p(v) for v in prior])
        changes.append(recent - base)
    if not changes:
        return 0.0
    changes.sort()
    return changes[len(changes) // 2]


def load_weights():
    with open(WEIGHTS_PATH) as f:
        return json.load(f)


def predict_gain_log(w, feats):
    z = [(x - m) / s for x, m, s in zip(feats, w["mean"], w["std"])]
    return w["y_mean"] + sum(c * zi for c, zi in zip(w["coef"], z))


def decide(snapshot, w):
    """Return the ranked list of game ids for one snapshot."""
    scored = []
    for g in snapshot.get("games", []):
        visits = float(g.get("visits", 0))
        if visits >= ELIGIBLE_MAX:
            continue
        pred = predict_gain_log(w, features(g))
        gain = math.expm1(pred) if pred > 0 else 0.0
        scored.append((visits + gain, str(g["id"])))
    drift = platform_drift(snapshot)
    if drift < DRIFT_EMPTY:
        return []
    if not scored or max(t for t, _ in scored) < GATE_TOTAL:
        return []
    if drift > DRIFT_VIRAL:
        k = 10
    elif drift > DRIFT_NORMAL:
        k = 8
    else:
        k = 3
    ranked = [gid for total, gid in sorted(scored, reverse=True)
              if total >= COUNT_CAP_TOTAL]
    return ranked[:k]


def resolve_paths(args):
    if len(args) >= 2:
        return args[0], args[1]
    if len(args) == 1:
        src = args[0]
        dst = src[:-3] + ".out" if src.endswith(".in") else src + ".out"
        return src, dst
    found = sorted(f for f in os.listdir("/input")
                   if f.endswith(".in")) if os.path.isdir("/input") else []
    if not found:
        raise SystemExit("usage: main.py <input.in> <output.out>")
    name = found[0]
    return os.path.join("/input", name), os.path.join("/output", name[:-3] + ".out")


def main():
    src, dst = resolve_paths(sys.argv[1:])
    with open(src) as f:
        snapshot = json.load(f)
    weights = load_weights()
    ranked = decide(snapshot, weights)
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(dst, "w") as f:
        f.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
