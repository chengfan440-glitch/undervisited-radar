#!/usr/bin/env python3
"""undervisited-radar: rank undervisited Roblox games by their chance of
passing 100,000 visits within 30 days, from one snapshot only.

Model (v2.3, fit on the 12 public practice snapshots):
  1. Spike filter: a one-day jump >3x the previous day marks a spike; spikers
     are projected from their pre-spike baseline at zero growth, never from
     the spike level. No breakout in the practice set ever had a jump >3.
  2. Growth projection: Theil-Sen (median pairwise) log-slope of the last 7
     days, capped at 0.20/day; sustained level = median of the last 2 days.
     (v2 used the median of the last 3 days. Daily visits compound
     multiplicatively, so a 3-day median understates a grower's current
     run-rate by ~17% at 20%/day growth; the 2-day median halves that bias.
     The last day alone is too noisy: LOSO falls to 8/12.)
     Projected 30-day visits = level * sum((1+g)^t, t=1..30).
  3. Logistic P(breakout) on the projection ratio (projected / needed),
     sustained level, favorites share (winsorized at 0.12) and session
     length (winsorized at 30 min, both ~95th percentile), age, history
     length, spike flag, and week-level platform signals (drift,
     established-games median slope, fraction growing), plus interactions
     that let the week gate the game-level signal and discount young launches.
  4. Week gate: if the established games' median slope is below -0.015 the
     platform is dead that week -> output an empty list (the only way to
     pass a no-breakout week).
  5. Adaptive list length: k = round(1.0 * sum of P over eligible games),
     clipped to [1, 10]. (v2 used 0.75. With the fresher level the ranking
     is sharper, so longer lists add correct picks instead of noise.)
     Short lists on quiet weeks (the DCG denominator punishes long lists
     when few break out), full lists on viral weeks.

LOSO validation of this exact spec (refit per fold, L2): mean DCG 0.677,
12/12 pass@0.4 (v2 spec: 0.620, 10/12). The gain holds at L2 10 (+0.018)
and L2 50 (+0.044). Per-case: p01 0.61, p02 0.70, p03 0.47, p04 0.49,
p05 0.59, p06 0.55, p07 0.49, p08 0.76, p09 0.47, p10-12 1.00.

House-checker validation of the final fitted model (in-sample, 13/13 pass,
byte-identical on re-run, 0.3-0.6 s/case under the 2 s cap): ex1 1.0000,
p01 0.6131, p02 0.7654, p03 0.4693, p04 0.4852, p05 0.5856, p06 0.5546,
p07 0.6285, p08 0.9364, p09 0.6267, p10-12 1.0000. Mean 0.744 (v2.1: 0.675).
Only p05 dips vs v2.1 (0.637 -> 0.586, still well above the 0.4 bar).

Pure standard library, deterministic (ties break by game id), no network,
no randomness, no clock. Reads /input/<id>.in, writes /output/<id>.out
(CLI args override both paths, for local testing).
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_weights():
    with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def theil_sen(d):
    """Median pairwise log-slope over nonzero days (day index = position)."""
    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 3:
        return 0.0
    sl = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            dx = pts[b][0] - pts[a][0]
            if dx > 0:
                sl.append((pts[b][1] - pts[a][1]) / dx)
    return statistics.median(sl) if sl else 0.0


def week_features(games):
    """Platform signals from every game in the snapshot (incl. ineligible)."""
    lengths = [len(g["daily_visits"]) for g in games]
    L = min(lengths) if lengths else 0
    h = L // 2
    tot = [0] * L
    for g in games:
        d = g["daily_visits"]
        for i in range(L):
            tot[i] += d[i]
    if L > 0 and h > 0:
        drift = statistics.mean(tot[h:]) / max(1.0, statistics.mean(tot[:h])) - 1.0
    else:
        drift = 0.0
    slopes = [theil_sen(g["daily_visits"]) for g in games]
    med_slope = statistics.median(slopes) if slopes else 0.0
    frac_grow = (sum(1.0 for s in slopes if s > 0.05) / len(slopes)) if slopes else 0.0
    est = [theil_sen(g["daily_visits"]) for g in games if g["visits"] >= 25000]
    med_slope_est = statistics.median(est) if est else med_slope
    return drift, med_slope, med_slope_est, frac_grow


def game_features(g, wf):
    drift, _med_slope, med_slope_est, frac_grow = wf
    d = g["daily_visits"]
    visits = g["visits"]
    # largest day-over-day jump in the window (previous day > 20 only)
    jump = 0.0
    jump_day = -1
    for i in range(len(d) - 1):
        if d[i] > 20:
            r = d[i + 1] / d[i]
            if r > jump:
                jump = r
                jump_day = i + 1
    # sustained level: median of the last 2 days (v2.3; was 3). The freshest
    # days are the grower's current run-rate; a 3-day median lags it.
    med2 = statistics.median(d[-2:]) if d else 0.0
    base = None
    if jump > 3.0 and jump_day > 0:
        base = statistics.median(d[:jump_day]) if jump_day >= 2 else 0.0
    ts7 = theil_sen(d[-7:])
    nz = sum(1 for v in d if v > 0)
    if jump > 3.0 and base:
        level, gg = base, 0.0
    else:
        level, gg = med2, min(max(ts7, 0.0), 0.20)
    fut = level * sum((1.0 + gg) ** t for t in range(1, 31))
    need = 100000 - visits
    ratio = fut / max(1, need)
    log_ratio = math.log(max(0.01, ratio))
    return {
        "id": g["id"],
        "log_ratio": log_ratio,
        "log_med2": math.log(max(1.0, med2)),
        # quality signals are winsorized at ~their 95th percentile: beyond
        # that they are outliers, and the linear model would over-trust them
        # (a game with sess 49.8 or fav 0.15 is not 3x as likely to break out).
        "fav": min(g["favorites"] / max(1, visits), 0.12),
        "sess": min(g["avg_session_min"], 30.0),
        "age": g["days_since_release"],
        "nz": nz,
        "jump": 1.0 if jump > 3.0 else 0.0,
        "drift": drift,
        "med_slope_est": med_slope_est,
        "frac_grow": frac_grow,
        "lr_x_drift": log_ratio * drift,
        "lr_x_mslope": log_ratio * med_slope_est,
        "young_x_lr": (1.0 if nz <= 4 else 0.0) * log_ratio,
    }


def predict_prob(feat, wts):
    names = wts["features"]
    w = wts["w"]
    mu = wts["mu"]
    sd = wts["sd"]
    z = wts["b"]
    for j, name in enumerate(names):
        s = sd[j] if sd[j] != 0 else 1.0
        z += w[j] * (feat[name] - mu[j]) / s
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snap, wts):
    games = snap.get("games", [])
    if not games:
        return []
    wf = week_features(games)
    med_slope_est = wf[2]
    # week gate: dead platform -> empty list is the only passing answer
    if med_slope_est < wts["gate"]["cut"]:
        return []
    scored = []
    total_p = 0.0
    for g in games:
        if g["visits"] >= wts["eligibility_visits_lt"]:
            continue
        feat = game_features(g, wf)
        p = predict_prob(feat, wts)
        total_p += p
        scored.append((p, g["id"]))
    if not scored:
        return []
    scored.sort(key=lambda x: (-x[0], x[1]))
    k = int(round(wts["alpha"] * total_p))
    k = max(wts["min_k"], min(wts["max_k"], k))
    return [gid for _p, gid in scored[:k]]


def discover():
    in_dir = "/input"
    out_dir = "/output"
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in")) if os.path.isdir(in_dir) else []
    pairs = []
    for f in ins:
        stem = f[:-3]
        pairs.append((os.path.join(in_dir, f), os.path.join(out_dir, stem + ".out")))
    return pairs


def main(argv):
    wts = load_weights()
    if len(argv) >= 3:
        pairs = [(argv[1], argv[2])]
    elif len(argv) == 2:
        src = argv[1]
        dst = os.path.join("/output", os.path.basename(src)[:-3] + ".out") if src.endswith(".in") else "/output/out.out"
        pairs = [(src, dst)]
    else:
        pairs = discover()
    for src, dst in pairs:
        with open(src, "r", encoding="utf-8") as f:
            snap = json.load(f)
        ranked = rank_snapshot(snap, wts)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        with open(dst, "w", encoding="utf-8") as f:
            json.dump({"ranked": ranked}, f)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
