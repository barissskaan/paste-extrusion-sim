# Paste extrusion flow control

Imagine decorating a cake with a piping bag: if you slow your hand at a corner
but keep squeezing just as hard, you leave a blob. Paste also keeps coming out
after you stop squeezing, causing ooze. Thicker paste is harder to push through
the nozzle, so more material slips backwards through the screw clearance and
less reaches the print. This simulation compares four ways to control the
screw speed and keep the bead width consistent.

![Nominal width comparison along the toolpath](figures/toolpath_width.png)

## Model

The example prints a 200 × 120 mm perimeter, zigzag infill and two interrupted
wall sections (1,870 mm printed). Dotted lines are travels. The hero colour
scale is centred on the 12 mm target and saturates above 24 mm; metrics are
never clipped.

- **Motion:** trapezoidal path-speed profiles with reachability lookahead.
  Junction deviation limits corner speed; extrusion sequences and travels
  start and end at rest.
- **Motor:** $\tau_m\dot n=n_{cmd}-n$, with symmetric speed and slew limits.
- **Screw and paste:** drag flow is $V_{rev}n$; pressure-driven backflow
  is $p/R_{slip}$.

  $$Q_{screw}=V_{rev}n-\frac{p}{R_{slip}},\qquad Q_{out}=\frac{p}{R}$$

  $$C\dot p=V_{rev}n-\frac{p}{R_{slip}}-\frac{p}{R}$$

  $$Q_{out,ss}=V_{rev}n\frac{R_{slip}}{R+R_{slip}},\qquad
  \tau=C\frac{RR_{slip}}{R+R_{slip}}$$

  Pressure is integrated exponentially at each time step; it remains
  continuous when nozzle resistance $R$ jumps, while nozzle flow changes
  immediately. Pressure is clamped at ambient gauge pressure.
- **Sensor:** Gaussian pressure noise followed by a 15 ms low-pass filter.
- **Bead:** deposit $Q_{out}\Delta t$ into 1 mm arc-length bins. Width is
  $w_i=V_i/(h\Delta s_i)$. Stationary end ooze goes into the last printed
  bin; all off-extrusion flow and its travel/stringing subset are counted
  separately.

All parameters in `config.py` are illustrative, not machine measurements.

| Parameter | Value |
|---|---:|
| Nozzle / layer height / target width | 10 / 6 / 12 mm |
| Print / travel feed | 60 / 120 mm/s |
| Acceleration / junction deviation | 150 mm/s² / 0.5 mm |
| Screw displacement / speed / slew limit | 2,000 mm³/rev / 6 rev/s / 100 rev/s² |
| Nozzle / slip resistance | 0.0008 / 0.0056 bar·s/mm³ |
| Compliance / motor lag / nominal effective flow lag | 714.29 mm³/bar / 30 ms / 0.5 s |
| Target cruise flow / pressure | 4,320 mm³/s / 3.46 bar |
| Raw pressure noise / integration step | 0.02 bar / 1 ms |

Nominal slip consumes 12.5% of drag flow. The slower illustrative print-head
acceleration keeps pressure advance more trackable within the drive limits.
The same compliance and slip resistance are used when nozzle resistance
increases.

## Strategies

Let $Q^*=whv$ be target flow and $g=1+R/R_{slip}$ the nominal slip
compensation.

- **A — Constant:** $n_{cmd}=gwhv_{nom}/V_{rev}$ while printing,
  zero otherwise. Calibrated at cruise speed, ignores slowdown.
- **B — Speed feedforward:** $n_{cmd}=gQ^*/V_{rev}$.
  Compensates motion and nominal slip, not the flow lag.
- **C — Pressure advance:** commands the inverse of the nominal first-order
  flow model, $n_{ref}=g(Q^*+\tau\dot Q^*)/V_{rev}$. Uses the planned derivative,
  12 ms Gaussian smoothing and a motor-lag inverse; optional retract
  (default on, −0.6 rev/s for 120 ms after each stop).
- **D — Adaptive estimated-flow PI:** C plus a mass-balance observer
  $\hat Q=V_{rev}n-p/R_{slip}-C\dot p$ using filtered measurements.
  A PI on filtered target minus estimated flow supplies the dosing correction,
  with saturation-aware anti-windup and integral reset during extrusion-off.

For D, the same 15 ms sensor filter and additional 50 ms low-pass filter
are applied to pressure, actual screw delivery and target (about 65 ms
low-frequency delay, plus one sample). The derivative uses filtered pressure
to reduce noise. A 350 ms exponentially weighted conductance estimate fits
$\hat Q\approx p/\hat R$ when pressure and flow are sufficiently high.
It retunes **only** the advance derivative coefficient
$g\tau=C\hat R$; static slip compensation stays nominal so the PI corrects
the steady dosing error. Both C and D obey actuator speed and slew limits.

## Results

Nominal case (full report: [metrics.txt](figures/metrics.txt)):

| Strategy | All RMSE (mm) | Core RMSE (mm) | Corner overfill (%) | Start width (% target) | Ooze (mm³) | Ooze equiv. (mm) | Stringing (mm³) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A Constant | 15.608 | 4.644 | 242.00 | 62.50 | 8532.39 | 118.505 | 2752.00 |
| B Speed FF | 10.827 | 3.641 | 189.24 | 30.81 | 5676.81 | 78.845 | 1832.00 |
| C Advance | 0.631 | 0.602 | 10.82 | 96.12 | 4.13 | 0.057 | 1.04 |
| D Adaptive PI | 0.619 | 0.597 | 19.28 | 98.04 | 2.09 | 0.029 | 1.04 |

All-path RMSE includes every bin, including endpoint blobs; core excludes only
the first/last 5 mm per sequence. Corner overfill is measured within ±15 mm
of interior turns, start width over the first 20 mm of each sequence.
Ooze includes stringing. Equivalent ooze length is volume divided by the
target cross-section. Very large A/B endpoint widths represent volume
accumulated in 1 mm bins, not literal bead geometry.

Pressure advance reduces nominal all-path RMSE by **94.2%** versus B.

The PI loop in D is not free: in the nominal case it raises the worst corner overfill
from 10.8% to 19.3%, because the filtered flow estimate lags fast corner transients.
Its value shows up when the paste changes (next section).

### +30% nozzle resistance at 40% of active print time

| Strategy | All RMSE (mm) | Mean error after step (%) | Mean error after 2 s (%) | Straight-only error after 2 s (%) | Settled RMSE (mm) | Ooze (mm³) |
|---|---:|---:|---:|---:|---:|---:|
| C Advance | 1.853 | −5.588 | −4.883 | **−6.600** | 2.420 | 691.01 |
| D Adaptive PI | 0.726 | −0.998 | −0.644 | **+0.129** | 0.765 | 3.18 |

The straight-only metric uses 738 mm of path after 2 s settling, excluding
15 mm near corners and sequence ends. A 30% rise in nozzle resistance causes
a theoretical −3.61% constant-speed flow bias with unchanged nominal screw
speed. Finite straight stretches also contain residual pressure-advance
transients, explaining the larger −6.60% width error. D corrects both effects
and recovers steady dosing to within 1% (also independently tested on a long
straight).

![Viscosity drift comparison, including straight-section zoom](figures/drift_pi.png)

The zoom shows a 5-bin mean over faint raw 1 mm bins for readability;
all error metrics use unsmoothed volumes. In the robustness sweep, C's best
RMSE is 0.631 mm at the exact nominal time constant, rising to 7.105 mm at
0.25× and 2.613 mm at 2×, still below B's 10.827 mm.

More figures: [corner response](figures/corner_timeseries.png) ·
[width along path](figures/width_along_path.png) ·
[time constant sweep](figures/tau_sweep.png) ·
[metric comparison](figures/metrics_bar.png) ·
[perimeter animation](figures/print.gif) (10 fps; blobs represented by disks).

## Run

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
MPLCONFIGDIR=.mplcache .venv/bin/python run_demo.py
MPLCONFIGDIR=.mplcache .venv/bin/python -m pytest -q
```

The demo regenerates the report, six PNGs and GIF in `figures/`.

## Limitations and next step

- The linear lumped model neglects shear-thinning, yield stress,
  viscoelasticity and flow-dependent resistance. Parameters are illustrative.
- Rectangular beads neglect spreading and layer interaction; robot dynamics
  are limited to trapezoidal scalar speed profiles.
- The observer assumes known compliance $C$, known slip resistance
  $R_{slip}$ and measured actual screw speed. In practice, slip resistance
  can drift too, motivating a direct flow/weight measurement (e.g. a load cell
  on the material hopper) as a slower outer control loop.
- Reverse screw rotation decompresses paste; negative nozzle flow and air
  ingestion are not modelled.

**Next step:** port the planner and step generation to an STM32 Nucleo-F401RE,
with timer-driven step pulses and G-code over UART.
