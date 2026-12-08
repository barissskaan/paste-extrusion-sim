"""Conservative volume accounting and one-dimensional bead profiles."""
from dataclasses import dataclass
import numpy as np
from config import Config
from planner import Motion
from controllers import Run


@dataclass
class Bead:
    s: np.ndarray  # printed arc length (travel omitted)
    path_s: np.ndarray  # global toolpath arc length
    x: np.ndarray
    y: np.ndarray
    width: np.ndarray
    volume: np.ndarray
    lengths: np.ndarray
    sequence: np.ndarray
    local_s: np.ndarray
    sequence_length: np.ndarray
    corner: np.ndarray
    ooze: float  # all material deposited while off, including stringing
    stringing: float  # subset of ooze on nonprinting moves
    stationary_off: float  # ooze at endpoints; attributed to bead when applicable
    unassigned: float
    total: float


def deposit(motion: Motion, run: Run, cfg: Config) -> Bead:
    columns = [[] for _ in range(11)]
    volumes = run.q*cfg.dt
    off = ~motion.extrude
    moving_off = off & (motion.segment >= 0)
    assigned = np.zeros(len(volumes), dtype=bool)
    printed_offset = 0.
    for seq in np.unique(motion.sequence[motion.extrude]):
        indices = np.flatnonzero(motion.sequence == seq)
        i0, i1 = motion.segment[indices[[0, -1]]]
        start, end = motion.boundaries[[i0, i1+1]]
        length = end-start
        edges = np.r_[np.arange(0., length-1e-9, cfg.bin_size), length]
        sizes = np.diff(edges)
        local = (edges[:-1]+edges[1:])/2
        s = start+local
        bins = np.clip(np.searchsorted(edges, motion.s[indices]-start, side="right")-1,
                       0, len(local)-1)
        volume = np.bincount(bins, weights=volumes[indices], minlength=len(local))
        assigned[indices] = True
        # Stationary ooze at a sequence endpoint is physically in its last
        # bin, but still counted as off-volume in the separate ooze metric.
        at_end = off & ~moving_off & ~assigned & (np.abs(motion.s-end) < 1e-8)
        volume[-1] += volumes[at_end].sum()
        assigned[at_end] = True
        segs = motion.segments[i0:i1+1]
        seg_bounds = motion.boundaries[i0:i1+2]
        vertices = np.array([seg.start for seg in segs]+[segs[-1].end])
        x = np.interp(s, seg_bounds, vertices[:, 0])
        y = np.interp(s, seg_bounds, vertices[:, 1])
        turns = []
        for k in range(len(segs)-1):
            a = vertices[k+1]-vertices[k]
            b = vertices[k+2]-vertices[k+1]
            if np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)) < 0.999:
                turns.append(seg_bounds[k+1])
        corner = np.any(np.abs(s[:, None]-np.array(turns)) <= 15, axis=1)
        width = volume/(sizes*cfg.h)
        for col, data in zip(columns, (printed_offset+local, s, x, y, width, volume,
                                     sizes, np.full(len(s), seq), local,
                                     np.full(len(s), length), corner)):
            col.append(data)
        printed_offset += length
    arrays = [np.concatenate(col) for col in columns]
    unassigned = volumes[~assigned & ~moving_off].sum()
    stringing = volumes[moving_off].sum()
    total = arrays[5].sum()+stringing+unassigned
    return Bead(*arrays, volumes[off].sum(), stringing, volumes[off & ~moving_off].sum(),
                unassigned, total)


def metrics(bead: Bead, cfg: Config) -> dict[str, float]:
    def rmse(mask):
        return float(np.sqrt(np.average((bead.width[mask]-cfg.w_target)**2,
                                        weights=bead.lengths[mask])))
    core = (bead.local_s >= 5) & (bead.sequence_length-bead.local_s >= 5)
    first = bead.local_s < 20
    mean_start = np.average(bead.width[first], weights=bead.lengths[first])
    return {
        "rmse": rmse(np.ones(len(bead.s), dtype=bool)),
        "core_rmse": rmse(core),
        "corner_overfill": max(0., float(np.max(bead.width[bead.corner], initial=0)/cfg.w_target-1)*100),
        "start_width_pct": 100*mean_start/cfg.w_target,
        "ooze": bead.ooze,
        "ooze_length": bead.ooze/cfg.area,
        "stringing": bead.stringing,
    }
