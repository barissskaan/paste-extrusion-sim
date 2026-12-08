"""Generate the reproducible comparison, numerical report and figures."""
from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", ".mplcache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
import numpy as np
from config import Config
from gcode import load_gcode
from planner import plan, Motion
from controllers import simulate, Run
from deposition import deposit, metrics, Bead
from animation import perimeter_gif

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
COLORS = dict(A="#D55E00", B="#0072B2", C="#009E73", D="#CC79A7")
LABELS = dict(A="A · Constant", B="B · Speed FF", C="C · Advance", D="D · Adaptive PI")


def setup():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#263238", "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.18, "legend.frameon": False,
        "lines.linewidth": 1.45, "axes.axisbelow": True,
    })


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def settled_straight_mask(bead: Bead, motion: Motion, run: Run, cfg: Config) -> np.ndarray:
    """Bin centres at least 15 mm from turns and sequence boundaries, after settling."""
    assert run.drift_index is not None
    settle_idx = min(len(motion.s)-1, run.drift_index+round(cfg.drift_settle/cfg.dt))
    return ((bead.path_s >= motion.s[settle_idx]) & ~bead.corner
            & (bead.local_s >= 15) & (bead.sequence_length-bead.local_s >= 15))


def drift_metrics(bead: Bead, motion: Motion, run: Run, cfg: Config):
    assert run.drift_index is not None
    cutoff = motion.s[run.drift_index]
    settle_idx = min(len(motion.s)-1, run.drift_index+round(cfg.drift_settle/cfg.dt))
    after = bead.path_s >= cutoff
    settled = bead.path_s >= motion.s[settle_idx]

    def stats(mask):
        error = bead.width[mask] - cfg.w_target
        weights = bead.lengths[mask]
        return (100*np.average(error, weights=weights)/cfg.w_target,
                np.sqrt(np.average(error**2, weights=weights)),
                100*np.average(np.abs(error), weights=weights)/cfg.w_target)

    return stats(after), stats(settled), stats(settled_straight_mask(bead, motion, run, cfg))


def hero(beads, motion, cfg):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.7), layout="constrained")
    norm = TwoSlopeNorm(vmin=0, vcenter=cfg.w_target, vmax=2*cfg.w_target)
    cmap = LinearSegmentedColormap.from_list("width", ["#005B9A", "#B0B0B0", "#B74700"])
    for (key, b), ax in zip(beads.items(), axes.flat):
        # Each bin has its own straight/vertex-aware geometric line; do not
        # connect separate sequences or draw a straight shortcut across corners.
        lines, widths = [], []
        for s, length, width in zip(b.path_s, b.lengths, b.width):
            lo, hi = s-length/2, s+length/2
            vertices = motion.boundaries[(motion.boundaries > lo) & (motion.boundaries < hi)]
            ss = np.r_[lo, vertices, hi]
            xx = np.interp(ss, motion.s, motion.x)
            yy = np.interp(ss, motion.s, motion.y)
            for p0, p1 in zip(np.c_[xx, yy][:-1], np.c_[xx, yy][1:]):
                lines.append([p0, p1])
                widths.append(width)
        lc = LineCollection(lines, cmap=cmap, norm=norm, linewidths=4,
                            array=np.asarray(widths), capstyle="butt")
        ax.add_collection(lc)
        for seg in motion.segments:
            if not seg.extrude:
                ax.plot(*np.array([seg.start, seg.end]).T, ls=":", lw=0.9,
                        c="#9E9E9E", zorder=0)
        ax.set(xlim=(-10, 210), ylim=(-10, 155), aspect="equal",
               xlabel="X [mm]", ylabel="Y [mm]",
               title=f"{LABELS[key]}  |  RMSE {metrics(b, cfg)['rmse']:.2f} mm")
    fig.colorbar(lc, ax=axes, label="Bead width [mm]", extend="max", shrink=.85,
                 ticks=[0, 6, 12, 18, 24])
    fig.suptitle("Same toolpath, four extrusion controllers", fontsize=15, weight="bold")
    save(fig, "toolpath_width.png")


def corner_plot(motion, runs):
    corner = motion.boundaries[1]
    i = int(np.searchsorted(motion.s, corner))
    t = motion.t-motion.t[i]
    mask = (t >= -0.8) & (t <= 0.8)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True, layout="constrained")
    axes[0].plot(t[mask], motion.v[mask], c="#3D3D3D", label="Planned speed")
    axes[0].set_ylabel("Speed [mm/s]")
    for key in "BC":
        axes[1].plot(t[mask], runs[key].q[mask], color=COLORS[key],
                     label=f"{key} · nozzle flow")
    axes[1].plot(t[mask], runs["C"].target[mask], "--", color="#444444", label="Target flow")
    axes[1].set_ylabel("Flow [mm³/s]")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, fontsize=9)
    axes[2].plot(t[mask], runs["C"].cmd[mask], c=COLORS["C"], label="Screw command C")
    axes[2].plot(t[mask], runs["C"].n[mask], c="#666666", ls="--", label="Actual screw speed")
    axes[2].set(ylabel="Screw speed [rev/s]", xlabel="Time relative to corner [s]")
    axes[2].legend(loc="upper right", fontsize=9)
    for ax in axes:
        ax.axvline(0, color="#888888", ls=":", lw=1)
    fig.suptitle("Pressure advance anticipates the first 90° corner", fontsize=14, weight="bold")
    save(fig, "corner_timeseries.png")


def sequence_lines(ax, b, key, **kwargs):
    for i, seq in enumerate(np.unique(b.sequence)):
        mask = b.sequence == seq
        ax.plot(b.s[mask], b.width[mask], color=COLORS[key], label=LABELS[key] if i == 0 else None,
                **kwargs)


def width_axis(ax, cfg):
    ax.axhline(cfg.w_target, color="#444444", ls="--", lw=1, label=f"{cfg.w_target:g} mm target")
    ax.set(ylabel="Width [mm]", xlabel="Printed arc length [mm]", ylim=(0, None))
    ax.set_yscale("symlog", linthresh=24)
    ax.set_yticks([0, 6, 12, 18, 24, 60, 120, 300, 600])
    ax.set_yticklabels(["0", "6", "12", "18", "24", "60", "120", "300", "600"])


def width_plot(beads, cfg):
    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    for key,b in beads.items():
        sequence_lines(ax, b, key, lw=.9, alpha=.9)
    width_axis(ax, cfg)
    ymax = max(b.width.max() for b in beads.values())
    ax.set_ylim(0, ymax*1.15)
    for seq in np.unique(beads["A"].sequence)[1:]:
        b=beads["A"]; start=b.s[b.sequence==seq][0]-.5
        ax.axvline(start, color="#999999", lw=.8, ls=":")
    ax.legend(ncol=5, loc="upper center")
    ax.set_title("Bead width along printed path  ·  linear below 24 mm, logarithmic above")
    save(fig, "width_along_path.png")


def drift_plot(motion, runs, beads, cfg):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.4), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1, 1]})
    b = beads["C"]
    idx = runs["C"].drift_index
    drift_s = np.interp(motion.s[idx], b.path_s, b.s)
    settle_idx = min(len(motion.s)-1, idx+round(cfg.drift_settle/cfg.dt))
    settle_s = np.interp(motion.s[settle_idx], b.path_s, b.s)
    for key in "CD":
        sequence_lines(axes[0], beads[key], key, lw=.95)
        straight = settled_straight_mask(beads[key], motion, runs[key], cfg)
        _, _, stats = drift_metrics(beads[key], motion, runs[key], cfg)
        # Show raw bins faintly and a centred 5-bin mean within each retained
        # stretch. At 60 mm/s, alternating 16/17 samples per 1 mm bin create
        # quantization ripple even at constant flow; metrics stay unsmoothed.
        raw = np.where(straight, beads[key].width, np.nan)
        smoothed = np.convolve(raw, np.ones(5)/5, mode="same")
        axes[1].plot(beads[key].s, raw, color=COLORS[key], lw=.7, alpha=.23)
        axes[1].plot(beads[key].s, smoothed, color=COLORS[key], lw=1.7,
                     label=f"{LABELS[key]} ({stats[0]:+.2f}% mean error)")
        axes[2].plot(motion.t, runs[key].p, color=COLORS[key], label=LABELS[key], lw=1)
    width_axis(axes[0], cfg)
    axes[0].set_ylim(0, max(b.width.max() for b in beads.values())*1.2)
    axes[0].set_title("All printed bins (linear below 24 mm)")
    axes[0].axvspan(drift_s, settle_s, color="#BBBBBB", alpha=.22, label="2 s settling")
    axes[0].axvline(drift_s, color="#555555", ls=":", label="+30% nozzle resistance")
    axes[1].axhline(cfg.w_target, color="#444444", ls="--", lw=1, label="Target")
    axes[1].set(xlim=(settle_s, b.s[-1]+1), xlabel="Printed arc length [mm]",
                ylabel="Width [mm]", title="Settled straight sections · 5-bin mean over raw 1 mm bins")
    axes[1].set_ylim(top=axes[1].get_ylim()[1]+.55)
    axes[2].axvspan(motion.t[idx], motion.t[settle_idx], color="#BBBBBB", alpha=.22)
    axes[2].axvline(motion.t[idx], color="#555555", ls=":", label="+30% nozzle resistance")
    axes[2].set(xlabel="Time [s]", ylabel="Barrel pressure [bar]", title="Pressure response")
    axes[0].legend(ncol=3, loc="upper left", fontsize=8)
    axes[1].legend(ncol=3, loc="upper center", fontsize=9)
    axes[2].set_ylim(top=axes[2].get_ylim()[1]+.55)
    axes[2].legend(ncol=3, loc="upper left", fontsize=9)
    fig.suptitle("Nozzle resistance step: screw slip and estimated-flow correction", fontsize=14, weight="bold")
    save(fig, "drift_pi.png")


def sweep_plot(ratios, errors, b_rmse):
    fig, ax = plt.subplots(figsize=(7.8, 4.5), layout="constrained")
    ax.plot(ratios, errors, "o-", color=COLORS["C"], label="C · Advance", ms=4)
    ax.axhline(b_rmse, color=COLORS["B"], ls="--", label="B · Speed FF")
    ax.axvline(1, lw=1, ls=":", color="#555555", label="Exact model")
    ax.set(xlabel="Model / true flow time constant [–]", ylabel="All-path width RMSE [mm]",
           title="Sensitivity to pressure-advance model mismatch")
    ax.legend()
    save(fig, "tau_sweep.png")


def bar_plot(values):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.1), layout="constrained")
    items = [
        ("rmse", "All-path RMSE [mm]"), ("core_rmse", "Core RMSE [mm]"),
        ("corner_overfill", "Max corner overfill [%]"), ("start_width_pct", "Start width [% target]"),
        ("ooze_length", "Ooze equivalent length [mm]"), ("stringing", "Travel stringing [mm³]"),
    ]
    for (key, title), ax in zip(items, axes.flat):
        vals = [values[s][key] for s in "ABCD"]
        bars = ax.bar(list("ABCD"), vals, color=[COLORS[s] for s in "ABCD"], width=.65)
        ax.bar_label(bars, labels=[f"{v:.3f}" if v < 1 else f"{v:.1f}" for v in vals], fontsize=8,
                     padding=-12 if key == "start_width_pct" else 3,
                     color="white" if key == "start_width_pct" else "black")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(max(vals), 100 if key == "start_width_pct" else 0)*1.22+1e-6)
        if key == "start_width_pct":
            ax.axhline(100, color="#444444", ls="--", lw=.9)
    fig.suptitle("Nominal comparison · A constant / B speed FF / C advance / D adaptive PI",
                 fontsize=13, weight="bold")
    save(fig, "metrics_bar.png")


def main():
    cfg = Config()
    OUT.mkdir(exist_ok=True)
    setup()
    motion = plan(load_gcode(ROOT/"examples/part.gcode", cfg.print_feed), cfg)
    runs = {s: simulate(motion, cfg, s) for s in "ABCD"}
    beads = {s: deposit(motion, r, cfg) for s,r in runs.items()}
    values = {s: metrics(b,cfg) for s,b in beads.items()}
    drift_runs = {s: simulate(motion, cfg, s, drift=True) for s in "CD"}
    drift_beads = {s: deposit(motion,r,cfg) for s,r in drift_runs.items()}
    ratios = np.linspace(.25, 2., 15)
    errors = [metrics(deposit(motion, simulate(motion,cfg,"C",tau_model=ratio*cfg.tau_flow),cfg),cfg)["rmse"]
              for ratio in ratios]
    lines = [
        "Paste extrusion — reproducible metrics",
        f"dt={cfg.dt*1000:g} ms | printed length={sum(s.length for s in motion.segments if s.extrude):.1f} mm "
        f"| toolpath length={motion.s[-1]:.2f} mm | duration={motion.t[-1]:.3f} s",
        f"Target width={cfg.w_target:g} mm | layer height={cfg.h:g} mm | nominal flow={cfg.area*cfg.print_feed:.0f} mm³/s",
        f"Nominal slip loss={100*(1-1/cfg.slip_gain):.1f}% of drag flow | R={cfg.R:g} | R_slip={cfg.R_slip:g} bar s/mm³ "
        f"| C={cfg.C:.3f} mm³/bar | nominal tau={cfg.tau_flow:g} s",
        "RMSE all = every printed bin, including stationary endpoint ooze; core excludes first/last 5 mm per sequence.",
        "Start width = mean first 20 mm (% target); underfill = 100 minus this value.",
        "Ooze includes travel stringing; saturation counts are 1 ms command samples (amplitude / slew).",
    ]

    def table(title, rs, bs):
        lines.extend(["", title, "Strategy   RMSE all   RMSE core   Corner max   Start width   Ooze volume   Ooze length   Stringing    Saturation",
                      "              [mm]        [mm]        [%]          [%]         [mm³]         [mm]         [mm³]       [amp/slew]"])
        for s,r in rs.items():
            v=metrics(bs[s],cfg)
            lines.append(f"{s:>4} {v['rmse']:12.3f} {v['core_rmse']:11.3f} {v['corner_overfill']:11.2f} "
                         f"{v['start_width_pct']:13.2f} {v['ooze']:13.2f} {v['ooze_length']:13.3f} "
                         f"{v['stringing']:12.2f} {r.amplitude_limited:8d}/{r.slew_limited:<6d}")
    table("Scenario 1 — nominal", runs, beads)
    table("Scenario 2 — +30% resistance at 40% of active print time", drift_runs, drift_beads)
    lines.extend(["", "Drift width error (signed mean %, RMSE mm, mean absolute error % of target):"])
    equilibrium_bias = (cfg.R+cfg.R_slip)/(cfg.R*cfg.drift_factor+cfg.R_slip)-1
    lines.append(f"Analytical C constant-speed equilibrium bias: {100*equilibrium_bias:+.3f}% "
                 "(straight-path metric can also include residual transients).")
    for s,r in drift_runs.items():
        after, settled, straight = drift_metrics(drift_beads[s], motion, r, cfg)
        lines.append(f"{s}: after step {after[0]:+.3f}%, {after[1]:.3f} mm, {after[2]:.3f}% | "
                     f"after {cfg.drift_settle:g} s settling {settled[0]:+.3f}%, {settled[1]:.3f} mm, {settled[2]:.3f}%")
        included = settled_straight_mask(drift_beads[s], motion, r, cfg)
        lines.append(f"   Settled straight sections only (exclude 15 mm near turns and sequence ends; "
                     f"{drift_beads[s].lengths[included].sum():.0f} mm): {straight[0]:+.3f}% mean width error")
    lines.extend(["", "Scenario 3 — tau_model/tau_true, C all-path RMSE [mm]"])
    lines.extend(f"{ratio:.3f}  {error:.3f}" for ratio,error in zip(ratios,errors))
    report="\n".join(lines)+"\n"
    (OUT/"metrics.txt").write_text(report)
    print(report, end="")
    hero(beads,motion,cfg)
    corner_plot(motion,runs)
    width_plot(beads,cfg)
    drift_plot(motion,drift_runs,drift_beads,cfg)
    sweep_plot(ratios,errors,values["B"]["rmse"])
    bar_plot(values)
    perimeter_gif(motion, runs, cfg, OUT/"print.gif")


if __name__ == "__main__":
    main()
