"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input),
writes one JSON line {"label": ..., "onset_time": ...} per case to
MAKEFUN_OUTPUT_DIR (default /output), same stem. Python 3.13 stdlib only.

Method (all in log10 amplitude space, where multiplicative changes are
additive and medians are robust to heavy tails):
  1. Drop low inactive-floor readings: the largest gap in the sorted log
     values, when it separates a low cluster from the bulk.
  2. Rules A/B: <15 active readings, or active span <14 days, is
     insufficient_data, regardless of shape.
  3. Remove isolated glitches (single readings far from a rolling median).
  4. Bin the cleaned series (~0.75 day bins), then scan for a step, a
     spike (elevated interval with recovery) and a linear rise.
  5. A change is confirmed only with >=6 readings spanning >=10 days
     before onset and >=7 readings spanning >=14 days after it; a
     tail-only departure is insufficient_data (rule C), unless the tail
     merely returns to an earlier regime (then no_change).
"""

import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def mad_sigma(xs):
    if not xs:
        return 0.0
    m = med(xs)
    return 1.4826 * med([abs(x - m) for x in xs])


def floor_threshold(y, t):
    """Return a log-value cut below which readings are inactive floor.

    The largest gap between consecutive sorted log values, if it is
    wide (>0.15 dex) and the low cluster really is a floor rather than
    a pre-change baseline: either it sits far below the upper cluster
    (>1.2 dex between cluster medians -- a 16x step would be needed
    to mistake it, and observed steps are <=5x) or its readings are
    interleaved in time with the upper cluster's (a baseline occupies
    one contiguous block; floor readings recur alongside active ones).
    None when there is no such gap.
    """
    n = len(y)
    if n < 8:
        return None
    s = sorted(y)
    gaps = []
    for i in range(1, n - 4):
        gap = s[i] - s[i - 1]
        if gap > 0.15:
            gaps.append((gap, i))
    # try the widest gaps first: a lone glitch can own the widest gap
    # while the real floor gap is the next one down
    gaps.sort(reverse=True)
    for _gap, i in gaps:
        cut = 0.5 * (s[i - 1] + s[i])
        low = [j for j in range(n) if y[j] <= cut]
        high = [j for j in range(n) if y[j] > cut]
        if len(low) < 2 or len(high) < 5:
            continue
        med_low = med([y[j] for j in low])
        med_high = med([y[j] for j in high])
        if med_high - med_low > 1.2:
            return cut
        t_low = [t[j] for j in low]
        t_high = [t[j] for j in high]
        low_span = t_low[-1] - t_low[0]
        if low_span <= 0:
            continue
        overlap = min(t_low[-1], t_high[-1]) - max(t_low[0], t_high[0])
        if overlap / low_span > 0.3:
            return cut
    return None


def deglitch(ts, ys):
    """Drop isolated single readings far from their rolling median.

    Runs of >=2 deviating readings are real features (steps, spikes),
    not glitches, so only lone outliers are removed.
    """
    n = len(ys)
    if n < 7:
        return list(range(n))
    resid = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neigh = [ys[j] for j in range(lo, hi) if j != i]
        resid.append(ys[i] - med(neigh))
    sig = max(mad_sigma(resid), 0.01)
    thr = max(0.30, 6.0 * sig)
    flag = [abs(r) > thr for r in resid]
    keep = []
    for i in range(n):
        if not flag[i]:
            keep.append(i)
            continue
        # lone flag only: a flagged neighbour on either side means a run
        left = flag[i - 1] if i > 0 else False
        right = flag[i + 1] if i + 1 < n else False
        if not (left or right):
            continue  # isolated glitch: drop
        keep.append(i)
    return keep


def bin_series(ts, ys):
    """Median-bin the series into ~0.75-day bins.

    Returns (bin_time, bin_level, bin_count) lists.
    """
    span = ts[-1] - ts[0]
    nb = int(span / 0.75) + 1
    nb = max(12, min(nb, 240))
    width = span / nb if span > 0 else 1.0
    t0 = ts[0]
    buckets = {}
    for t, y in zip(ts, ys):
        k = int((t - t0) / width)
        if k >= nb:
            k = nb - 1
        buckets.setdefault(k, []).append((t, y))
    bt, by, bc = [], [], []
    for k in sorted(buckets):
        pts = buckets[k]
        bt.append(med([p[0] for p in pts]))
        by.append(med([p[1] for p in pts]))
        bc.append(len(pts))
    return bt, by, bc


def onset_from_bin(bt, k, ts):
    """Midpoint between the adjacent cleaned active readings bracketing
    bin time bt[k] (the checker allows +-4 days around that bracket)."""
    tc = bt[k]
    lo = None
    hi = None
    for t in ts:
        if t < tc:
            lo = t
        elif hi is None:
            hi = t
            break
    if lo is None:
        return float(hi if hi is not None else ts[-1])
    if hi is None:
        return float(lo)
    return 0.5 * (lo + hi)


def seg_cost(by, a, b, level):
    return sum(abs(v - level) for v in by[a:b])


def classify(ts, vs):
    n = len(ts)
    y = [math.log10(v) for v in vs]

    # 1. inactive floor readings
    cut = floor_threshold(y, ts)
    act = [i for i in range(n) if cut is None or y[i] > cut]
    at = [ts[i] for i in act]
    ay = [y[i] for i in act]

    # 2. rules A / B (glitches count as active readings here)
    if len(act) < 15 or (at[-1] - at[0]) < 14.0:
        return "insufficient_data", None

    # 3. glitches (shape analysis only)
    keep = deglitch(at, ay)
    ct = [at[i] for i in keep]
    cy = [ay[i] for i in keep]
    if len(ct) < 8:
        ct, cy = at, ay

    bt, by, bc = bin_series(ct, cy)
    nb = len(bt)
    if nb < 6:
        return "no_change", None
    # linear-space bins too: a rise is linear in amplitude, so its kink
    # (onset) is sharp in linear space but blurred in log space
    _, byl, _ = bin_series(ct, [10.0 ** v for v in cy])

    # prefix sums for fast segment means on bins
    pre = [0.0]
    prec = [0]
    for v, c in zip(by, bc):
        pre.append(pre[-1] + v)
        prec.append(prec[-1] + c)

    def seg_mean(a, b):
        return (pre[b] - pre[a]) / (b - a) if b > a else 0.0

    def confirm(onset):
        """Exact confirmation on active readings (glitches included).

        Returns 'ok', 'tail' (post side too short -> rule C) or 'pre'
        (baseline side too short -> not a confirmable onset).
        """
        pre_ts = [t for t in at if t < onset]
        post_ts = [t for t in at if t >= onset]
        if len(post_ts) < 7 or (post_ts[-1] - post_ts[0]) < 14.0:
            return "tail"
        if len(pre_ts) < 6 or (pre_ts[-1] - pre_ts[0]) < 10.0:
            return "pre"
        return "ok"

    def regime_return(onset_idx, base, tail_lvl):
        """True when the tail level matches an earlier sustained regime
        (a return to an earlier high level, not a new departure).
        Only windows fully before the onset bin are considered."""
        if tail_lvl is None or base is None:
            return False
        for w in range(0, max(0, onset_idx - 7)):
            win = med(by[w:w + 8])
            if abs(win - tail_lvl) < 0.08 and abs(win - base) > 0.08:
                return True
        return False

    cost0 = seg_cost(by, 0, nb, med(by))
    tail_info = None  # (onset, onset_bin_idx, base) of a tail departure

    # --- M3: spike (elevated interval with recovery) ---
    # mean-scan shortlist, then median-based checks on the best few
    cands = []
    for a in range(1, nb - 1):
        for b in range(a + 2, nb):
            if prec[b] - prec[a] < 3:
                continue
            inside = seg_mean(a, b)
            outside = (pre[a] + (pre[nb] - pre[b])) / (a + (nb - b))
            cands.append((inside - outside, a, b))
    cands.sort(reverse=True)
    spike = None
    for elev_mean, a, b in cands[:5]:
        med_in = med(by[a:b])
        med_out = med(by[:a] + by[b:])
        elev = med_in - med_out
        if elev <= 0.10:
            continue
        if bt[b - 1] - bt[a] < 2.5 or prec[b] - prec[a] < 3:
            continue
        # the elevated interval must be a minority of the series
        # (a step's whole post region is not a spike)
        if bt[b - 1] - bt[a] > 0.5 * (bt[-1] - bt[0]):
            continue
        # recovery must be sustained, not one stray low bin after it
        if nb - b < 2 or prec[nb] - prec[b] < 5:
            continue
        if bt[-1] - bt[b] < 2.0:
            continue
        frac = sum(1 for v in by[a:b]
                   if v > med_out + 0.5 * elev) / (b - a)
        if frac < 0.6:
            continue
        pre_lvl = med(by[:a])
        post_lvl = med(by[b:])
        if abs(post_lvl - pre_lvl) >= max(0.10, 0.4 * elev):
            continue
        if prec[a] < 6 or bt[a] - bt[0] < 10.0:
            continue
        if prec[nb] - prec[a] < 7 or bt[-1] - bt[a] < 14.0:
            continue
        onset = onset_from_bin(bt, a, ct)
        if confirm(onset) != "ok":
            continue
        spike = (elev, a, pre_lvl)
        break
    if spike is not None:
        elev, a, pre_lvl = spike
        onset = onset_from_bin(bt, a, ct)
        return "spike_recovery", round(float(
            min(max(onset, ts[0]), ts[-1])), 4)

    # --- M2: sustained rise (constant, then a rising line), in LINEAR
    # space: the rise is linear in amplitude, so the kink is sharp
    # there; in log space the same rise looks like one long line and
    # the breakpoint lands far too early. ---
    # prefix sums over the linear bins for fast least squares
    lpre = [0.0]
    lpret = [0.0]
    lprett = [0.0]
    lprety = [0.0]
    for t, v in zip(bt, byl):
        lpre.append(lpre[-1] + v)
        lpret.append(lpret[-1] + t)
        lprett.append(lprett[-1] + t * t)
        lprety.append(lprety[-1] + t * v)

    def llsq_line(a, b):
        m = b - a
        if m < 2:
            return (byl[a] if a < b else 0.0, 0.0)
        st = lpret[b] - lpret[a]
        stt = lprett[b] - lprett[a]
        sty = lprety[b] - lprety[a]
        sy = lpre[b] - lpre[a]
        den = m * stt - st * st
        if abs(den) < 1e-12:
            return (sy / m, 0.0)
        slope = (m * sty - st * sy) / den
        return ((sy - slope * st) / m, slope)

    def lline_cost(a, b, inter, slope):
        return sum(abs(byl[i] - (inter + slope * bt[i]))
                   for i in range(a, b))

    cost0_lin = sum(abs(v - med(byl)) for v in byl)
    best_rise = None  # (cost, s, inter, slope, pre_med)
    for s in range(1, nb):
        if prec[s] < 6 or prec[nb] - prec[s] < 7:
            continue
        if bt[s - 1] - bt[0] < 10.0 or bt[-1] - bt[s] < 14.0:
            continue
        pre_med = med(byl[:s])
        inter, slope = llsq_line(s, nb)
        if slope <= 0:
            continue
        cost = (sum(abs(v - pre_med) for v in byl[:s])
                + lline_cost(s, nb, inter, slope))
        if best_rise is None or cost < best_rise[0]:
            best_rise = (cost, s, inter, slope, pre_med)
    rise_cand = None  # (s, inter, slope, pre_med) in linear space
    if best_rise is not None:
        cost, s, inter, slope, pre_med = best_rise
        total = slope * (bt[-1] - bt[s])
        end_lvl = inter + slope * bt[-1]
        if (total > 0.20 * pre_med and end_lvl > pre_med * 1.15
                and cost < 0.9 * cost0_lin):
            rise_cand = (s, inter, slope, pre_med)

    # --- M1: step (two constant levels, abrupt jump) ---
    best_step = None  # (cost, s, d)
    for s in range(1, nb):
        if prec[s] < 6 or prec[nb] - prec[s] < 7:
            continue
        if bt[s - 1] - bt[0] < 10.0 or bt[-1] - bt[s] < 14.0:
            continue
        pre_med = med(by[:s])
        post_med = med(by[s:])
        d = post_med - pre_med
        cost = (seg_cost(by, 0, s, pre_med)
                + seg_cost(by, s, nb, post_med))
        if best_step is None or cost < best_step[0]:
            best_step = (cost, s, d)
    step_cand = None  # (s, d) in log space
    if best_step is not None:
        cost, s, d = best_step
        jump = abs(med(by[s:s + 3]) - med(by[max(0, s - 3):s]))
        if d > 0.045 and jump > 0.5 * d and cost < 0.9 * cost0:
            step_cand = (s, d)

    # --- decide rise vs step: a rise keeps climbing through the end
    # (log-space post trend), a step flattens at its plateau ---
    def post_trend_log(s):
        post = by[s:]
        third = max(1, len(post) // 3)
        return med(post[-third:]) - med(post[:third])

    def rise_onset(s, inter, slope, pre_med):
        # where the fitted rise line meets the baseline level
        # (robust to the breakpoint's own jitter); fall back to the
        # breakpoint bin when the crossing is far from it
        xsect = (pre_med - inter) / slope if slope > 0 else bt[s]
        if abs(xsect - bt[s]) > 7.0:
            return onset_from_bin(bt, s, ct)
        return xsect

    if rise_cand is not None and post_trend_log(rise_cand[0]) > 0.15:
        s, inter, slope, pre_med = rise_cand
        onset = rise_onset(s, inter, slope, pre_med)
        verdict = confirm(onset)
        if verdict == "ok":
            return "sustained_rise", round(float(
                min(max(onset, ts[0]), ts[-1])), 4)
        if verdict == "tail" and tail_info is None:
            tail_info = (onset, s, math.log10(pre_med)
                         if pre_med > 0 else None)

    if step_cand is not None:
        s, d = step_cand
        onset = onset_from_bin(bt, s, ct)
        verdict = confirm(onset)
        if verdict == "ok":
            return "step_stable", round(float(
                min(max(onset, ts[0]), ts[-1])), 4)
        if verdict == "tail" and tail_info is None:
            tail_info = (onset, s, med(by[:s]))

    if rise_cand is not None:
        # a real level shift the step scan rejected (no abrupt jump):
        # a gradual change, best read as a rise
        s, inter, slope, pre_med = rise_cand
        onset = rise_onset(s, inter, slope, pre_med)
        verdict = confirm(onset)
        if verdict == "ok":
            return "sustained_rise", round(float(
                min(max(onset, ts[0]), ts[-1])), 4)
        if verdict == "tail" and tail_info is None:
            tail_info = (onset, s, math.log10(pre_med)
                         if pre_med > 0 else None)

    if tail_info is not None:
        # a clear upward departure only at the very end (rule C):
        # insufficient, unless the tail merely returns to an earlier
        # sustained regime (then it is no change at all)
        onset, s_idx, base = tail_info
        tail_vals = [yy for tt, yy in zip(ct, cy) if tt >= onset]
        tail_lvl = med(tail_vals) if tail_vals else None
        if regime_return(s_idx, base, tail_lvl):
            return "no_change", None
        return "insufficient_data", None

    # Rule C, short tail: the scans need >=7 post-onset readings, so a
    # departure confined to the last 2-6 readings never becomes a
    # candidate above. Detect it directly: a clear elevation at the
    # very end, too short to confirm, is insufficient_data -- unless
    # it is a return to an earlier regime or a decayed transient.
    for k in range(2, 7):
        if len(ct) < k + 6:
            continue
        tail = cy[-k:]
        base_win = cy[-k - 12:-k] if len(cy) >= k + 12 else cy[:-k]
        if len(base_win) < 6:
            continue
        base_med = med(base_win)
        tail_med = med(tail)
        if tail_med - base_med <= 0.12:
            continue
        if sum(1 for v in tail if v > base_med + 0.05) < k - 1:
            continue
        if cy[-1] < tail_med - 0.15:
            continue  # decayed back: a restart transient, not a change
        if ct[-1] - ct[-k] >= 14.0:
            continue
        mid = 0.5 * (ct[-k - 1] + ct[-k])
        if ct[-1] - mid >= 7.0:
            continue
        bin_idx = next((i for i, b in enumerate(bt) if b >= ct[-k]),
                       nb - 1)
        if regime_return(bin_idx, base_med, tail_med):
            continue
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
