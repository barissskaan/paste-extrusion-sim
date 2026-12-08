"""Junction deviation, reachability lookahead and sampled trapezoids."""
from dataclasses import dataclass
import math
import numpy as np
from config import Config
from gcode import Segment


@dataclass
class Motion:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    v: np.ndarray
    s: np.ndarray  # total toolpath distance, including travel
    extrude: np.ndarray
    segment: np.ndarray  # -1 for stationary off dwell
    sequence: np.ndarray  # -1 off
    segments: list[Segment]
    junctions: np.ndarray
    boundaries: np.ndarray  # segment start distance + final endpoint


def junction_speed(left: Segment, right: Segment, cfg: Config) -> float:
    """Grbl junction deviation; straight=feed, reversal=0."""
    if not (left.extrude and right.extrude and left.sequence == right.sequence):
        return 0.0
    u = (np.array(left.end) - left.start) / left.length
    w = (np.array(right.end) - right.start) / right.length
    sin_half = math.sqrt(max(0.0, (1 + np.clip(u @ w, -1, 1)) / 2))
    limit = min(left.feed, right.feed)
    if sin_half >= 1 - 1e-12:
        return limit
    return min(limit, math.sqrt(cfg.a_max * cfg.junction_deviation * sin_half / (1 - sin_half)))


def plan(segments: list[Segment], cfg: Config) -> Motion:
    if not segments:
        raise ValueError("Cannot plan an empty path")
    lengths = np.array([seg.length for seg in segments])
    bounds = np.r_[0, np.cumsum(lengths)]
    j = np.zeros(len(segments) + 1)
    for i in range(1, len(segments)):
        j[i] = junction_speed(segments[i - 1], segments[i], cfg)
    # A tiny margin lets every segment duration land exactly on the 1 ms grid.
    a = cfg.a_max * 0.995
    def lookahead():
        for i in range(len(segments) - 1, -1, -1):
            j[i] = min(j[i], math.sqrt(j[i + 1]**2 + 2 * a * lengths[i]))
        for i in range(len(segments)):
            j[i + 1] = min(j[i + 1], math.sqrt(j[i]**2 + 2 * a * lengths[i]))

    def profile(i):
        length, v0, v1 = lengths[i], j[i], j[i + 1]
        peak = min(segments[i].feed, math.sqrt(a * length + (v0**2 + v1**2) / 2))
        t_acc, t_dec = (peak - v0) / a, (peak - v1) / a
        d_acc, d_dec = (v0 + peak) * t_acc / 2, (v1 + peak) * t_dec / 2
        duration = t_acc + t_dec + max(0, length - d_acc - d_dec) / peak
        ticks = max(1, math.ceil(duration / cfg.dt - 1e-10))
        T = ticks * cfg.dt
        # Fit a trapezoid with the exact endpoint speeds and integer duration.
        # L = peak*T - ((peak-v0)^2 + (peak-v1)^2)/(2a).
        b = a*T + v0 + v1
        k = a*length + (v0*v0 + v1*v1)/2
        fitted = 2*k/(b + math.sqrt(max(0., b*b-4*k)))
        if fitted >= max(v0, v1):
            peak = fitted
            t = np.arange(ticks)*cfg.dt
            remaining = T-t
            t_acc, t_dec = (peak-v0)/a, (peak-v1)/a
            v = np.minimum(np.minimum(v0+a*t, peak), v1+a*remaining)
            distance = np.where(t < t_acc, v0*t+a*t*t/2,
                                np.where(remaining < t_dec,
                                         length-v1*remaining-a*remaining**2/2,
                                         (v0+peak)*t_acc/2+peak*(t-t_acc)))
            return v, distance

        # A nearly monotone acceleration profile can require a tiny valley
        # after tick rounding. Use discrete feasible envelopes at full a_max,
        # preserving endpoint speeds, exact distance and acceleration limit.
        while True:
            t = np.arange(ticks+1)*cfg.dt
            lo = np.maximum(0., np.maximum(v0-cfg.a_max*t, v1-cfg.a_max*(t[-1]-t)))
            hi = np.minimum(segments[i].feed,
                            np.minimum(v0+cfg.a_max*t, v1+cfg.a_max*(t[-1]-t)))
            low_area = np.trapezoid(lo, dx=cfg.dt)
            high_area = np.trapezoid(hi, dx=cfg.dt)
            if low_area > length+1e-10:
                return None  # junction must slow down before quantization
            if high_area >= length-1e-10:
                fraction = (length-low_area)/max(high_area-low_area, 1e-15)
                v = lo+np.clip(fraction, 0., 1.)*(hi-lo)
                distance = np.r_[0., np.cumsum((v[:-1]+v[1:])*cfg.dt/2)]
                return v[:-1], distance[:-1]
            ticks += 1

    # Rare sub-tick segments / pure ramps may be infeasible on the grid.
    # Re-run reachability if either shared boundary needs to be slower.
    while True:
        lookahead()
        profiles = [profile(i) for i in range(len(segments))]
        bad = [i for i, p in enumerate(profiles) if p is None]
        if not bad:
            break
        for i in bad:
            j[i:i+2] *= 0.9

    columns = [[] for _ in range(7)]

    def append(x, y, v, s, printing, segment, sequence):
        n = len(v)
        for col, value in zip(columns, (x, y, v, s, printing, segment, sequence)):
            col.append(np.broadcast_to(value, (n,)).copy())

    def dwell(i, duration):
        n = round(duration / cfg.dt)
        if n:
            append(*segments[i].end, np.zeros(n), bounds[i + 1], False, -1, -1)

    for i, seg in enumerate(segments):
        length = lengths[i]
        v, distance = profiles[i]
        xy = np.array(seg.start) + (np.array(seg.end)-seg.start)*distance[:, None]/length
        append(xy[:, 0], xy[:, 1], v, bounds[i]+distance, seg.extrude, i,
               seg.sequence if seg.extrude else -1)
        last_print = seg.extrude and (i == len(segments)-1 or
                      not segments[i+1].extrude or seg.sequence != segments[i+1].sequence)
        if last_print and i < len(segments)-1:
            dwell(i, cfg.stop_dwell)
    dwell(len(segments)-1, cfg.final_dwell)
    # A terminal sample makes the endpoint explicit even with zero final dwell.
    append(*segments[-1].end, np.zeros(1), bounds[-1], False, -1, -1)
    x, y, v, s, extrude, segment, sequence = map(np.concatenate, columns)
    return Motion(np.arange(len(x))*cfg.dt, x, y, v, s, extrude.astype(bool),
                  segment.astype(int), sequence.astype(int), segments, j, bounds)
