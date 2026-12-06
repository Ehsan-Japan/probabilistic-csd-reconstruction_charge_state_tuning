"""Fig. 8 (proposed Sec. 2.4.4): the step detector and its threshold, worked
through for one pixel P of the Fig. 7 device (sample_451, w = 2 px).

    python paper_figures/programs/make_fig8.py

Regenerated from data only: the numbers come from the caches of
make_step_threshold_figure.py (step_threshold_figure.json) and
docs/charge_states/make_step_value_explained.py (step_value_explained.json),
and are checked with make_step_threshold_figure.check() before drawing.

Layout (17 cm wide, two rows, no banners):
    (a) strip map with P, Q, R   (b) their 5 x 5 neighborhoods, stacked
    (c) signal along the V1 sweep   (d) step-value histogram   (e) F1@1 vs q
After drawing, every text is tested against every other text, line, marker
and bar, and against the figure edge; the script stops on any overlap.

Output: manuscript/jjap/3_methods/figures/Fig8.{pdf,eps,png,tif} (600 dpi),
copied to manuscript/revision_1/Fig8_vector/.
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_step_threshold_figure as M                   # noqa: E402

import matplotlib                                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.colors import to_rgb                     # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402
from matplotlib.patches import Rectangle                 # noqa: E402

OUT = os.path.join(ROOT, "manuscript", "jjap", "3_methods", "figures")
ACC = os.path.join(ROOT, "manuscript", "revision_1", "Fig8_vector")
BASE = os.path.join(OUT, "Fig8")

# (user) V1 dark blue, V2 blue: the blues of Fig. 7 (kept lines, U-Net line)
V1C, V2C, LINEC = "#0b2f6b", "#2563eb", "#d00000"
KEPT_C = "#0b2f6b"
STRIP_C, UNET_C = "#bfd3f8", "#2563eb"       # Fig. 7(b): CHECK_C, LINE_C                           # retained pixels, Fig. 7(k)
CUMC, OTHERC = "#0072B2", "#bdbdbd"
MAP_BOTH, MAP_ONE, MAP_NONE, MAP_RAY = "#bfd3f8", "#f8dfa6", "#6b7280", \
    "#e5e7eb"
MEAS_C, CROSS_C, GRID = "#bfd3f8", "#c0392b", "#c8c8c8"   # Fig. 7(c)
DOT_R = 0.3                                  # dot radius, px (Fig. 7)
INK, FRAME = "#111827", "#444444"
KEEP_BG = "#e8f1f8"                         # retained region (opaque: EPS)
WC = {"1": "#56B4E9", "2": "#0072B2", "3": "#CC79A7"}
FS = 7.5                                     # body text, pt (>= 7 pt)
LW = 0.6

plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.labelsize": FS,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial", "hatch.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

# (user, 2026-12-05) a final panel (f): the result, true lines against the
# retained pixels, in the window of (b).  Three rows: (a) (b) / (c) (d) /
# (e) (f), with (f) under (b) at the same size, so the two compare cell by
# cell.
# (user, 2026-12-06) the strip map is (a), left; the three windows are (b),
# stacked in the right column with an arrow from each pixel of (a) to its
# window; every panel has the same width COLW, in two columns XL, XR.
COLW, XL, XR = 2.55, 0.55, 3.70              # inches
NR, NC = 13, 19                              # the window of the strip maps
HB = COLW * NR / NC                          # height of (a) and (f)
Y3 = 0.42                                    # bottom of row 3: (e), (f)
# (user, 2026-12-06) the three windows in a row under the map, with short
# arrows from the map's lower edge; (b) and (c) stacked to the right of (a)
Y2 = Y3 + HB + 0.62                          # bottom of (c) and of (a)'s row
HC, HBB = 1.17, 1.25                         # heights of (c) and (b)
YB = Y2 + HC + 0.25 + 0.50                   # bottom of (b)
TOP = YB + HBB                               # top of (a) and (b)
BY = TOP - HB                                # bottom of the map of (a)
GW = 0.72                                    # side of each window
GY = BY - 0.45 - GW                          # bottom of the windows
WF, HF = 17.0 / 2.54, TOP + 0.10             # inches
# (user, 2026-12-06) the map and the three windows are one panel (a); the
# other panels are (b)-(e)


def data():
    with open(M.CACHE, encoding="utf-8") as fh:
        d = json.load(fh)
    sv = M.step_value_data()
    M.check(d, sv)                           # every number of the figure
    # (f): paper_figures/programs/fig8_kept.py, from run_19's sweep_lines
    with open(os.path.join(M.OUT, "fig8_kept.json"), encoding="utf-8") as fh:
        k = json.load(fh)
    kept, tested = np.array(k["kept"], bool), np.array(k["tested"], bool)
    st = np.array(sv["zoom_strip"], bool)
    u1, u2 = np.array(sv["zoom_v1"], bool), np.array(sv["zoom_v2"], bool)
    assert k["device"] == sv["device"] and kept.shape == st.shape
    assert np.array_equal(tested, st & (u1 | u2)) and not (kept & ~tested).any()
    assert k["n_kept"] == d["n_kept"] and k["n_kept_near"] == d["kept_near"]
    sv["zoom_kept"] = kept
    sv["zoom_unet"] = np.array(k["unet"], bool)
    assert not (sv["zoom_unet"] & ~st).any()
    return d, sv


def draw(d, sv):
    fig = plt.figure(figsize=(WF, HF))

    def ax_at(x, y, w, h):                   # inches from the bottom left
        return fig.add_axes([x / WF, y / HF, w / WF, h / HF])

    def letter(ax_, lab, x=0.97, y=0.95):
        """Panel letter as in Fig. 7 (make_step_decision_figure.letter)."""
        ax_.text(x, y, "(%s)" % lab, transform=ax_.transAxes, ha="right",
                 va="top", fontsize=7.5, fontweight="bold", zorder=10,
                 gid="letter", bbox=dict(boxstyle="round,pad=0.2",
                                         fc="white", ec="#999999", lw=0.6))

    def frame(ax_):                          # as Fig. 7: bare, 0.6 pt
        ax_.set_xticks([])
        ax_.set_yticks([])
        for s_ in ax_.spines.values():
            s_.set_visible(True)
            s_.set_color(FRAME)
            s_.set_linewidth(0.6)

    def grid(ax_, nx, ny):                   # as Fig. 7(c)
        for k_ in range(nx + 1):
            ax_.axvline(k_ - 0.5, color=GRID, lw=0.2, zorder=3, gid="grid")
        for k_ in range(ny + 1):
            ax_.axhline(k_ - 0.5, color=GRID, lw=0.2, zorder=3, gid="grid")

    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle

    def ring(ax_, x, y):                     # as the ring of Fig. 7(c)
        ax_.add_patch(Circle((x, y), 0.5, fill=False, ec="#111111", lw=0.9,
                             zorder=9))

    def into(ax_, x1, y1, x0, y0, colr):     # arrow into a sweep, Fig. 7(c)
        ax_.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=7,
                     annotation_clip=False,
                     arrowprops=dict(arrowstyle="-|>", color=colr, lw=0.9,
                                     mutation_scale=6, shrinkA=0,
                                     shrinkB=0))

    m = np.array(sv["zoom_measured"], bool)
    st = np.array(sv["zoom_strip"], bool)
    u1 = np.array(sv["zoom_v1"], bool)
    u2 = np.array(sv["zoom_v2"], bool)
    tr = np.array(sv["zoom_true"], bool)
    nr, nc = m.shape
    py, px = 6, 9                            # P in the zoom
    assert st[py, px] and u1[py, px] and u2[py, px]

    def pick(cls):
        want = {"both": st & u1 & u2, "one": st & (u1 ^ u2),
                "none": st & ~u1 & ~u2}[cls]
        c = [(abs(y - py) + abs(x - px), y, x)
             for y, x in zip(*np.nonzero(want))
             if 2 <= y < nr - 2 and 2 <= x < nc - 2]
        return min(c)[1:]

    ex = {"P": pick("both"), "Q": pick("one"), "R": pick("none")}
    assert ex["P"] == (py, px)

    # ---------------- (a) the strip around P, as Fig. 7(c) ---------------
    assert (nr, nc) == (NR, NC)
    hb, wb = HB, COLW
    bx, by = XL, BY
    ax = ax_at(bx, by, wb, hb)
    ax_map = ax
    # (user, 2026-12-05) two colors only, as Fig. 7(b): the swept strip
    # light blue, the binarized U-Net line blue
    img = np.ones((nr, nc, 3))
    img[st] = to_rgb(STRIP_C)
    img[sv["zoom_unet"]] = to_rgb(UNET_C)
    ax.imshow(img, origin="lower", interpolation="nearest")
    grid(ax, nc, nr)
    ty, tx = np.nonzero(tr)                  # the true line: red dots
    dots = [Circle((x, y), DOT_R) for y, x in zip(ty, tx)]
    pc = ax.add_collection(PatchCollection(dots, fc=LINEC, ec="none",
                                           zorder=5, gid="dots"))
    pc._dot_list = dots
    # teal: the V1 sweep of Fig. 7(e) through P; orange: P's V2 window
    c0 = px - sv["cols"].index(sv["P"][1])
    nsw = len(sv["cols"])
    # a white edge keeps the blue frames visible on the blue U-Net cells
    from matplotlib import patheffects
    halo = [patheffects.withStroke(linewidth=2.6, foreground="white")]
    for rect in (Rectangle((c0 - 0.5, py - 0.5), nsw, 1, fill=False, ec=V1C,
                           lw=1.1, zorder=4),
                 Rectangle((px - 0.5, py - 1.5), 1, 3, fill=False, ec=V2C,
                           lw=1.1, zorder=4.1)):
        rect.set_path_effects(halo)
        ax.add_patch(rect)
    into(ax, c0 - 0.55, py, c0 - 2.0, py, V1C)
    into(ax, px, py - 1.55, px, py - 3.0, V2C)
    for an in ax.texts[-2:]:
        an.arrow_patch.set_path_effects(halo)
    for name, (cy, cx) in ex.items():
        ring(ax, cx, cy)
        # the name above the ring, on a small white box (Fig. 7 letter)
        ax.text(cx + (0.0 if name == "P" else 0.0), cy + 0.62, name,
                ha="center", va="bottom", fontsize=7, fontweight="bold",
                zorder=10, gid="name",
                bbox=dict(boxstyle="round,pad=0.12", fc="white",
                          ec="none"))
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(-0.5, nr - 0.5)
    frame(ax)
    ax.set_xlabel("$V_1$ →", labelpad=3, loc="right")
    ax.set_ylabel("$V_2$ →", labelpad=3)
    letter(ax, "a")
    # ---------------- (b) three 5 x 5 neighborhoods, stacked -----------
    # the style of Fig. 7(c): white = not measured, light blue = measured,
    # gray grid, 1.1 pt windows, black ring; no key (named in the caption)
    # left to right in the order of the pixels in the map (R, P, Q), so the
    # arrows do not cross
    g, gy = GW, GY
    order = sorted(ex, key=lambda k_: ex[k_][1])
    gap = (COLW - 3 * g) / 2
    gxs = {k_: XL + i_ * (g + gap) for i_, k_ in enumerate(order)}
    caps = {"P": "both directions", "Q": "one direction",
            "R": "not tested"}
    axs_a = {}
    for name in order:
        (cy, cx), cap, gx = ex[name], caps[name], gxs[name]
        ax = ax_at(gx, gy, g, g)
        axs_a[name] = ax
        w5 = m[cy - 2:cy + 3, cx - 2:cx + 3]
        img = np.ones((5, 5, 3))
        img[w5] = to_rgb(MEAS_C)
        both, one = u1[cy, cx] and u2[cy, cx], u1[cy, cx] ^ u2[cy, cx]
        # (user, 2026-12-06) the center cell as in the map of (a): measured,
        # light blue; P, Q and R differ only by their windows and crosses
        assert m[cy, cx]
        ax.imshow(img, origin="lower", interpolation="nearest")
        grid(ax, 5, 5)
        for (rx, ry, rw, rh), col, good in (
                ((0.5, 1.5, 3, 1), V1C, u1[cy, cx]),
                ((1.5, 0.5, 1, 3), V2C, u2[cy, cx])):
            ax.add_patch(Rectangle((rx, ry), rw, rh, fill=False, ec=col,
                                   lw=1.1, zorder=4,
                                   ls="-" if good else (0, (2.2, 1.4))))
        ring(ax, 2, 2)
        for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            if not m[cy + dy, cx + dx]:
                xx, yy, h = 2 + dx, 2 + dy, 0.22
                for sgn in (1, -1):
                    ax.plot([xx - h, xx + h], [yy - sgn * h, yy + sgn * h],
                            color=CROSS_C, lw=1.1, solid_capstyle="round",
                            zorder=8, gid="grid")
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(-0.5, 4.5)
        frame(ax)
        fig.text((gx + g / 2) / WF, (gy - 0.05) / HF,
                 "%s\n%s" % (name, cap), ha="center", va="top",
                 linespacing=1.15)
    # (user, 2026-12-06) no box around (a)

    # a short arrow from the map's lower edge, under each pixel, to the top
    # of its window
    from matplotlib.patches import ConnectionPatch
    for name, (cy, cx) in ex.items():
        cp = ConnectionPatch(
            xyA=(cx, -0.5), coordsA=ax_map.transData, xyB=(0.5, 1.0),
            coordsB=axs_a[name].transAxes, arrowstyle="-|>", color=INK,
            lw=0.8, mutation_scale=7, shrinkA=1, shrinkB=1, zorder=12)
        fig.add_artist(cp)

    # ---------------- (c) signal along the V1 sweep ---------------------
    ax = ax_at(XR, YB, COLW, HBB)
    nsw = len(sv["cols"])
    n = np.arange(1, nsw + 1)
    z = 1e3 * np.array(sv["z"])
    ok = np.array(sv["ok"], bool)
    k = sv["jump"]["k"]                      # P's position on the sweep
    zk, zk1, zkm = z[k - 1], z[k], z[k - 2]
    ax.plot(n, z, "-", color=V1C, lw=0.9, zorder=3)
    ax.plot(n[ok], z[ok], "o", color=V1C, ms=4, mec="none", zorder=4)
    ax.plot(n[~ok], z[~ok], "o", mfc="white", mec=V1C, mew=0.9, ms=4,
            zorder=4)
    ax.plot([k], [zk], "s", color=INK, ms=4.6, zorder=5)

    def bracket(x, y0, y1, tick=0.09):
        ax.plot([x - tick, x, x, x - tick], [y0, y0, y1, y1], color=INK,
                lw=0.7, solid_joinstyle="miter", zorder=6)
    # d_k: from Z_k to Z_{k+1}, at k+1, with a dashed guide at Z_k
    xb = k + 1 + 0.28
    ax.plot([k, xb], [zk, zk], ls=(0, (2, 1.5)), color=INK, lw=0.5,
            zorder=2)
    bracket(xb, zk, zk1)
    ax.text(xb + 0.10, (zk + zk1) / 2, "$d_k$", va="center", ha="left")
    # d_{k-1}: from Z_{k-1} to Z_k, too small to see; labelled above it
    bracket(k - 0.30, zkm, zk, tick=0.07)
    ax.annotate("$d_{k-1}\\approx 0$", (k - 0.30, zk + 0.04),
                (k - 1.25, 0.42), ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.5,
                                shrinkA=1, shrinkB=1))
    ax.set_xlim(0.5, nsw + 0.5)
    ax.set_ylim(-0.15, 2.55)
    ax.set_xticks(n)
    ax.set_xticklabels([("$k$" if j == k else
                         "$k%+d$" % (j - k)).replace("+", "+")
                        .replace("-", "−") for j in n])
    ax.set_xlabel("Pixel along the $V_1$ sweep")
    ax.set_ylabel("Signal $Z$ ($10^{-3}$)")
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", color=V1C, mec="none", ms=4,
               label="tested along $V_1$"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=V1C, mew=0.9,
               ms=4, label="$V_1$ neighbor not measured"),
        Line2D([], [], ls="", marker="s", color=INK, ms=4.6, label="P")],
        loc="upper left", frameon=False, handletextpad=0.3,
        borderaxespad=0.1, labelspacing=0.3, bbox_to_anchor=(-0.02, 1.04))
    letter(ax, "b")

    # ---------------- (d) step values and threshold --------------------
    ax = ax_at(XR, Y2, COLW, HC)
    v = np.array(d["step"])
    near = np.array(d["near"], bool)
    T, q = d["threshold"], d["q"]
    pos = v > 0
    bins = np.logspace(np.log10(v[pos].min()), np.log10(v.max()), 42)
    _, _, bars = ax.hist([v[pos & ~near], v[pos & near]], bins=bins,
                         stacked=True, color=[OTHERC, LINEC], lw=0,
                         zorder=3)
    for b in bars[0]:
        b.set_hatch("//////")
        b.set_edgecolor("#6b6b6b")
        b.set_linewidth(0)
    ax.set_xscale("log")
    xlo, xhi = bins[0] / 1.15, bins[-1] * 1.35
    ax.set_xlim(xlo, xhi)
    ymax = ax.get_ylim()[1] * 1.32
    ax.set_ylim(0, ymax)
    ax.axvspan(T, xhi, color=KEEP_BG, lw=0, zorder=0, gid="bg")
    ax.axvline(T, color=INK, ls=(0, (3, 2)), lw=0.8, zorder=4)
    ax.set_xlabel("Step value $r$")
    ax.set_ylabel("Number of pixels")
    cb = ax.twinx()
    cb.spines["right"].set_visible(True)
    cb.spines["right"].set_color(CUMC)
    vs = np.sort(v[pos])
    frac = (np.arange(1, len(vs) + 1) + (~pos).sum()) / len(v)
    cb.plot(vs, frac, color=CUMC, lw=1.0, zorder=5)
    cb.plot([T, xhi], [q, q], color=CUMC, ls=(0, (1, 1.5)), lw=0.8)
    cb.set_ylim(0, 1.32)
    cb.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.tick_params(axis="y", colors=CUMC)
    cb.set_ylabel("Cumulative fraction", color=CUMC)
    cb.text(xhi / 1.12, q + 0.03, "$q = %.1f$" % q, color=CUMC,
            ha="right", va="bottom")
    cb.text(T * 1.10, 1.27, "$T = %.3f$" % T, ha="left", va="top")
    pv = sv["P_best"]
    hP = np.histogram(v[pos], bins=bins)[0][np.searchsorted(bins, pv) - 1]
    ax.annotate("P", (pv, hP + 2), (pv, ymax * 0.34), ha="center",
                va="bottom", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7,
                                mutation_scale=6, shrinkA=1, shrinkB=0))
    ax.legend(handles=[
        Rectangle((0, 0), 1, 1, fc=LINEC, lw=0,
                  label="within 1 px of a true line"),
        Rectangle((0, 0), 1, 1, fc=OTHERC, hatch="//////", ec="#6b6b6b",
                  lw=0, label="other")],
        loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2,
        frameon=False, handlelength=1.3, handletextpad=0.4,
        columnspacing=1.0, borderaxespad=0.15)
    letter(cb, "c")

    # ---------------- (e) choice of q -----------------------------------
    ax = ax_at(XL, Y3, COLW, HB)
    for b_, f in d["val_f1"].items():
        ax.plot(d["QS"], f, "o-", ms=2.2, lw=0.8, color=WC[b_],
                label="$w = %s$ px" % b_)
        ax.plot(d["q_by_w"][b_], max(f), "o", ms=6.5, mfc="none",
                mec=WC[b_], mew=0.9)
    ax.set_xlabel("Quantile level $q$")
    ax.set_ylabel("Mean F1@1 (validation)")
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(0.25, 1.02)
    ax.set_ylim(0.12, 1.08)
    letter(ax, "d")
    ax.legend(loc="lower left", frameon=False, handlelength=1.4,
              handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)

    # ---------------- (f) the result: retained pixels vs the true line -----
    # drawn as Fig. 7(k): retained pixels dark blue on white, gray grid, red
    # dots on the true line; the window, size and names of (b)
    ax = ax_at(XR, Y3, wb, hb)
    img = np.ones((nr, nc, 3))
    img[sv["zoom_kept"]] = to_rgb(KEPT_C)
    ax.imshow(img, origin="lower", interpolation="nearest")
    grid(ax, nc, nr)
    dots = [Circle((x, y), DOT_R) for y, x in zip(ty, tx)]
    pc = ax.add_collection(PatchCollection(dots, fc=LINEC, ec="none",
                                           zorder=5, gid="dots"))
    pc._dot_list = dots
    for name, (cy, cx) in ex.items():
        ax.text(cx, cy + 0.62, name, ha="center", va="bottom", fontsize=7,
                fontweight="bold", zorder=10, gid="name",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(-0.5, nr - 0.5)
    frame(ax)
    ax.set_xlabel("$V_1$ →", labelpad=3)
    ax.set_ylabel("$V_2$ →", labelpad=3)
    letter(ax, "e")
    return fig


def overlaps(fig):
    """Every text against every other text, every line/marker/bar, and the
    figure edge.  Returns a list of problems (empty = clean)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    # tick labels of ticks outside the view are kept but never drawn
    drawn, ticklabs = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                ticklabs |= {id(tk.label1), id(tk.label2)}
            for tk in axis._update_ticks():
                drawn |= {id(tk.label1), id(tk.label2)}
    texts = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in ticklabs and id(t) not in drawn:
            continue
        if t.get_visible() and t.get_text().strip():
            # the text alone (an Annotation's extent includes its arrow)
            bb = matplotlib.text.Text.get_window_extent(t, rend)
            if bb.width > 0:
                texts.append((t, bb))
    bad = []
    for i, (t, bb) in enumerate(texts):
        if (bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5
                or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5):
            bad.append("clipped: %r" % t.get_text())
        for t2, bb2 in texts[i + 1:]:
            if (t2.get_text() == t.get_text() and
                    abs(bb.x0 - bb2.x0) + abs(bb.y0 - bb2.y0) < 0.5):
                continue          # a twin axis repeating the same label
            if _inner(bb, 0.98, 0.9).overlaps(_inner(bb2, 0.98, 0.9)):
                bad.append("text/text: %r / %r" % (t.get_text(),
                                                   t2.get_text()))
    for ax in fig.axes:
        arts = []
        for ln in ax.lines:
            if ln.get_gid() in ("dots", "grid"):
                continue
            xy = ln.get_xydata()
            if len(xy) == 0:
                continue
            tr = ln.get_transform()
            pts = []
            joined = ln.get_linestyle() not in ("None", "", " ")
            for a_, b_ in (zip(xy[:-1], xy[1:]) if joined else ()):
                for s_ in np.linspace(0, 1, 40):
                    pts.append(a_ + s_ * (b_ - a_))
            pts = tr.transform(np.array(pts if pts else xy))
            arts.append(("line", ln, pts))
        for col_ in ax.collections:
            if col_.get_gid() == "dots":
                cen = ax.transData.transform(
                    [pa.center for pa in col_._dot_list]) \
                    if hasattr(col_, "_dot_list") else None
                if cen is not None:
                    arts.append(("line", col_, cen))
        for p in ax.patches:
            if p.get_gid() == "bg" or not p.get_visible():
                continue
            arts.append(("patch", p, p.get_window_extent(rend)))
        for t, bb in texts:
            if t.get_gid() == "oncell":
                continue
            inner = _inner(bb, 0.94, 0.80)
            for kind, a_, geo in arts:
                if kind == "line":
                    hit = ((geo[:, 0] > inner.x0) & (geo[:, 0] < inner.x1) &
                           (geo[:, 1] > inner.y0) & (geo[:, 1] < inner.y1))
                    if hit.any():
                        bad.append("text/line: %r" % t.get_text())
                        break
                else:
                    if geo.width <= 0 or not inner.overlaps(geo):
                        continue
                    frame = isinstance(a_, Rectangle) and not a_.get_fill()
                    if frame and _edge_free(inner, geo):
                        continue
                    bad.append("text/patch: %r / %s %s" % (
                        t.get_text(), type(a_).__name__, a_.get_gid()))
                    break
    return sorted(set(bad))


def _inner(bb, fx, fy):
    """bb shrunk about its centre (Bbox.shrunk keeps the lower-left)."""
    from matplotlib.transforms import Bbox
    dx, dy = bb.width * (1 - fx) / 2, bb.height * (1 - fy) / 2
    return Bbox.from_extents(bb.x0 + dx, bb.y0 + dy, bb.x1 - dx, bb.y1 - dy)


def _edge_free(inner, geo):
    """An unfilled frame only collides when one of its edges crosses."""
    xs = (geo.x0, geo.x1)
    ys = (geo.y0, geo.y1)
    for x in xs:
        if inner.x0 < x < inner.x1 and inner.y1 > geo.y0 and \
                inner.y0 < geo.y1:
            return False
    for y in ys:
        if inner.y0 < y < inner.y1 and inner.x1 > geo.x0 and \
                inner.x0 < geo.x1:
            return False
    return True


def main():
    d, sv = data()
    fig = draw(d, sv)
    bad = overlaps(fig)
    for b in bad:
        print("OVERLAP", b)
    os.makedirs(ACC, exist_ok=True)
    fig.savefig(BASE + ".pdf")
    # EPS: Type 3 fonts; Illustrator drops the Type 42 text of matplotlib EPS
    with plt.rc_context({"ps.fonttype": 3}):
        fig.savefig(BASE + ".eps")
    fig.savefig(BASE + ".png", dpi=600)
    plt.close(fig)
    from PIL import Image
    with Image.open(BASE + ".png") as im:
        im.convert("RGB").save(BASE + ".tif", dpi=(600, 600),
                               compression="tiff_lzw")
    for ext in ("pdf", "eps", "png", "tif"):
        shutil.copy2(BASE + "." + ext, os.path.join(ACC, "Fig8." + ext))
    print("wrote", BASE + ".{pdf,eps,png,tif}", "and copies in", ACC)
    if bad:
        sys.exit("%d overlaps" % len(bad))


if __name__ == "__main__":
    main()
