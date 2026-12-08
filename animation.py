"""Small, volume-based top-view animation of the first perimeter."""
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import Config
from controllers import Run
from planner import Motion


def perimeter_gif(motion: Motion, runs: dict[str, Run], cfg: Config, path: Path) -> None:
    """Draw deposited cross-sections at 10 fps; render endpoint ooze as a disk."""
    first = np.flatnonzero(motion.sequence == motion.sequence[motion.extrude][0])
    start, end = first[0], first[-1]+1
    dwell_end = end
    while dwell_end < len(motion.t) and motion.segment[dwell_end] == -1:
        dwell_end += 1
    start_s, end_s = motion.s[start], motion.s[end]
    length = end_s-start_s
    edges = np.r_[np.arange(0.,length,cfg.bin_size),length]
    bins = np.clip(np.searchsorted(edges,motion.s[first]-start_s,side="right")-1,0,len(edges)-2)
    x = np.interp(start_s+edges,motion.s,motion.x)
    y = np.interp(start_s+edges,motion.s,motion.y)
    xy = np.c_[x,y]
    vectors = np.diff(xy,axis=0)
    normals = np.c_[-vectors[:,1],vectors[:,0]] / np.linalg.norm(vectors,axis=1)[:,None]
    scale = 1.25
    size = (760,300)
    regular = ImageFont.load_default(size=15)
    heading = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=12)
    data = {key: np.zeros(len(edges)-1) for key in ("A","C")}
    ooze = {"A":0., "C":0.}
    frames = []
    step = max(1,round(.1/cfg.dt))
    frame_indices = list(range(start,dwell_end,step))
    if frame_indices[-1] != dwell_end-1:
        frame_indices.append(dwell_end-1)
    previous = start
    for tick in frame_indices:
        j = min(end,tick+1)
        for key in data:
            if j > previous:
                lo = previous-start
                hi = j-start
                data[key] += np.bincount(bins[lo:hi],weights=runs[key].q[previous:j]*cfg.dt,
                                         minlength=len(edges)-1)
            off = max(end,previous)
            if tick >= off:
                ooze[key] += runs[key].q[off:tick+1].sum()*cfg.dt
        previous = tick+1
        frame = Image.new("RGB",size,"#F6F7F8")
        draw = ImageDraw.Draw(frame)
        draw.text((20,8),"Rectangle perimeter  |  12 mm target bead",font=heading,fill="#263238")
        draw.text((625,11),f"{motion.t[tick]-motion.t[start]:4.1f} s",font=regular,fill="#263238")
        for i,key in enumerate(("A","C")):
            panel = 12+i*378
            draw.rounded_rectangle((panel,36,panel+358,285),radius=7,fill="white",outline="#CED4DA")
            color = "#D55E00" if key == "A" else "#009E73"
            draw.text((panel+12,44),"A  Constant speed" if key == "A" else "C  Pressure advance",
                      font=heading,fill=color)

            def screen(point):
                return (panel+54+point[0]*scale,239-point[1]*scale)

            draw.line([screen(p) for p in xy],fill="#DBE0E4",width=1)
            # One rectangle per printed bin, perpendicular to its centreline.
            # At the stationary endpoint, a 2-D disk represents additional
            # material at constant h instead of a fictitious giant line width.
            widths = data[key]/(cfg.h*np.diff(edges))
            for k in np.flatnonzero(widths>0):
                # Very short terminal bins can have enormous equivalent
                # widths. Draw excess volume as a compact blob instead.
                displayed = min(40., widths[k])
                offset = normals[k]*displayed/2
                points = [xy[k]+offset,xy[k+1]+offset,xy[k+1]-offset,xy[k]-offset]
                draw.polygon([screen(p) for p in points],fill=color)
                if widths[k] > displayed:
                    center = screen((xy[k]+xy[k+1])/2)
                    radius = math.sqrt((widths[k]-displayed)*(edges[k+1]-edges[k])/math.pi)*scale
                    draw.ellipse((center[0]-radius,center[1]-radius,center[0]+radius,center[1]+radius),fill=color)
            if ooze[key] > 0:
                center = screen(xy[-1])
                radius = math.sqrt(ooze[key]/(cfg.h*math.pi))*scale
                draw.ellipse((center[0]-radius,center[1]-radius,center[0]+radius,center[1]+radius),
                             fill=color,outline="#444444")
            cx,cy = screen((motion.x[min(tick,end)],motion.y[min(tick,end)]))
            r = cfg.nozzle*scale/2
            draw.ellipse((cx-r,cy-r,cx+r,cy+r),fill="white",outline="#263238",width=2)
            draw.ellipse((cx-2,cy-2,cx+2,cy+2),fill="#263238")
            draw.text((panel+12,268),f"Stationary ooze: {ooze[key]:.1f} mm^3",font=small,fill="#48545C")
        frames.append(frame)
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=100,loop=0,optimize=True)
