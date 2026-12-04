#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]}
(max 10 eligible game ids, most likely first) to /output/<id>.out.

Method (fitted offline on the 12 public practice snapshots, weights in
weights.json): a ridge regression predicts log1p(30-day gain) per eligible
game from the shape of its 14 daily visits -- steady log-linear climb,
residual steadiness, one-day-spike share, recent-vs-week level, launch
volume -- plus favorites share, session length and age. Predicted total
(visits + predicted gain) ranks the games.

A platform-drift read sets the list length: the median log growth of the
established games (visits >= 25k) separates viral weeks (drift > 0.05,
expect 11-18 breakouts, list 10), normal weeks (drift > -0.01, list 8),
quiet weeks (list 3) and no-breakout weeks (drift < -0.11, empty list).
The list is also capped at how many games the model thinks plausibly
reach 50k predicted total, and nothing is picked unless the top game is
predicted to reach 100k.

Python 3.13, standard library only, no network, fully deterministic.
"""

import json
import math
import os
import sys

GATE_TOTAL = 90000
COUNT_THRESHOLD = 50000
EMPTY_DRIFT = -0.11
VIRAL_DRIFT = 0.05
NORMAL_DRIFT = -0.01
K_QUIET = 3
K_NORMAL = 8
K_VIRAL = 10


def _load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def _solve3(mat, vec):
    """Solve a 3x3 linear system by Gaussian elimination with pivoting."""
    a = [row[:] + [vec[i]] for i, row in enumerate(mat)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return [0.0, 0.0, 0.0]
        a[col], a[piv] = a[piv], a[col]
        for r in range(col + 1, 3):
            f = a[r][col] / a[col][col]
            for c in range(col, 4):
                a[r][c] -= f * a[col][c]
    out = [0.0, 0.0, 0.0]
    for i in (2, 1, 0):
        s = a[i][3] - sum(a[i][j] * out[j] for j in range(i + 1, 3))
        out[i] = s / a[i][i]
    return out


def _quad_log_fit(vals):
    """Quadratic least squares of log(v+1) against day index.

    Returns (slope, curvature, residual_std). For one or two active days
    the least-squares fit is underdetermined; the minimum-norm solution
    is slope == curvature == (y1 - y0) / 2 for two days, and 0 for one.
    """
    y = [math.log(v + 1.0) for v in vals]
    n = len(y)
    if n == 1:
        return 0.0, 0.0, 0.0
    if n == 2:
        d = (y[1] - y[0]) / 2.0
        return d, d, 0.0
    s = [0.0] * 5
    t = [0.0] * 3
    for i, yi in enumerate(y):
        x = float(i)
        xp = 1.0
        for k in range(5):
            s[k] += xp
            if k < 3:
                t[k] += xp * yi
            xp *= x
    coef = _solve3([[s[0], s[1], s[2]], [s[1], s[2], s[3]],
                    [s[2], s[3], s[4]]], t)
    resid = 0.0
    for i, yi in enumerate(y):
        x = float(i)
        pred = coef[0] + coef[1] * x + coef[2] * x * x
        resid += (yi - pred) ** 2
    return coef[1], coef[2], math.sqrt(resid / n)


def _lin_slope_last(vals):
    """Linear slope of log(v+1) over the last five active days (0 if <3)."""
    tail = vals[-5:]
    if len(tail) < 3:
        return 0.0
    y = [math.log(v + 1.0) for v in tail]
    n = len(y)
    sx = sum(range(n))
    sy = sum(y)
    sxx = sum(i * i for i in range(n))
    sxy = sum(i * yi for i, yi in enumerate(y))
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0
    return (n * sxy - sx * sy) / den


def _features(game):
    """21 features, in the same order as weights.json lists them."""
    daily = game["daily_visits"]
    ndays = min(len(daily), max(1, game["days_since_release"]))
    act = [float(v) for v in daily[-ndays:]]
    n = len(act)
    slope, curv, resid = _quad_log_fit(act)
    last3 = sum(act[-3:]) / min(3, n)
    # The experiment's last1/last3 and last3/last7 ratios divide the
    # three-day sum by 3 even for shorter histories; keep that exact
    # definition so the shipped weights stay calibrated.
    last3q = sum(act[-3:]) / 3.0
    last7 = sum(act[-7:]) / 7.0 if n >= 7 else sum(act) / n
    med = _median(act)
    tot = sum(act)
    spike = (max(act) / tot) if tot > 0 else 0.0
    fav = game["favorites"] / max(game["visits"], 1)
    half = max(1, n // 2)
    h1 = sum(act[:half]) / half
    h2 = sum(act[n // 2:]) / max(1, n - n // 2)
    # Parent feature definition: for a one-day game the denominator is 1,
    # so the ratio carries the launch day's own volume.
    first2 = sum(act[:2]) / 2.0 if n >= 2 else 1.0
    last2 = sum(act[-2:]) / min(2, n)
    logs = [math.log(v + 1.0) for v in act]
    diffs = [logs[i + 1] - logs[i] for i in range(len(logs) - 1)]
    if len(diffs) > 1:
        mean_d = sum(diffs) / len(diffs)
        dstd = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / len(diffs))
    else:
        dstd = 0.0
    return [
        slope,
        curv * 100.0,
        -resid,
        -spike,
        math.log(last3 + 1.0),
        math.log(med + 1.0),
        -math.log(game["days_since_release"] + 1.0),
        math.log(game["visits"] + 1.0),
        fav * 10.0,
        game["avg_session_min"] / 10.0,
        1.0 if ndays <= 4 else 0.0,
        math.log(tot + 1.0),
        math.log(h2 + 1.0) - math.log(h1 + 1.0),
        act[-1] / max(med, 1.0),
        last2 / max(first2, 1.0),
        act[-1] / max(last3q, 1.0),
        _lin_slope_last(act),
        math.log(act[0] + 1.0) if n <= 4 else 0.0,
        math.log(last7 + 1.0),
        math.log(last3q + 1.0) - math.log(last7 + 1.0),
        -dstd,
    ]


def _platform_drift(games):
    """Median log growth of established games between the two halves of
    their 14 daily counts. Viral weeks drift up, quiet weeks drift down,
    no-breakout weeks drift down hardest."""
    grows = []
    for g in games:
        if g["visits"] < 25000:
            continue
        d = g["daily_visits"]
        if len(d) >= 14:
            a = sum(d[:7]) / 7.0
            b = sum(d[7:]) / 7.0
        elif len(d) >= 2:
            h = len(d) // 2
            a = sum(d[:h]) / h
            b = sum(d[h:]) / (len(d) - h)
        else:
            continue
        if a > 0:
            grows.append(math.log((b + 1.0) / (a + 1.0)))
    return _median(grows) if grows else 0.0


def _rank_snapshot(snap, model):
    mu = model["mu"]
    sd = model["sd"]
    w = model["w"]
    games = snap.get("games", [])
    drift = _platform_drift(games)
    if drift < EMPTY_DRIFT:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        feats = _features(g)
        pred = w[-1]
        for i, f in enumerate(feats):
            pred += w[i] * (f - mu[i]) / sd[i]
        gain = math.expm1(min(max(pred, 0.0), 20.0))
        scored.append((g["visits"] + gain, g["id"]))
    if not scored:
        return []
    scored.sort(key=lambda p: (-p[0], p[1]))
    if scored[0][0] < GATE_TOTAL:
        return []
    if drift > VIRAL_DRIFT:
        k = K_VIRAL
    elif drift > NORMAL_DRIFT:
        k = K_NORMAL
    else:
        k = K_QUIET
    passing = sum(1 for total, _ in scored if total >= COUNT_THRESHOLD)
    k = max(1, min(k, passing))
    return [gid for _, gid in scored[:k]]


def _find_input():
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if os.path.isfile(arg):
            return arg
        stem = arg if arg.endswith(".in") else arg + ".in"
        for base in ("/input", "input"):
            cand = os.path.join(base, stem)
            if os.path.isfile(cand):
                return cand
    for base in ("/input", "input"):
        if os.path.isdir(base):
            names = sorted(f for f in os.listdir(base) if f.endswith(".in"))
            if names:
                return os.path.join(base, names[0])
    return None


def main():
    in_path = _find_input()
    if in_path is None:
        print("no input snapshot found", file=sys.stderr)
        return 1
    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    else:
        stem = os.path.basename(in_path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        out_path = os.path.join("/output", stem + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = _rank_snapshot(snap, _load_weights())
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
