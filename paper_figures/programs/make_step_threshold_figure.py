"""Step detection and threshold, for one pixel P: the proposed Fig. 8.

    python paper_figures/programs/make_step_threshold_figure.py [--cached]

Device and half-width of Fig. 7 (sample_451, w = 2 px).  Three stages:
1. which pixels are tested (a); 2. the signal along the V1 sweep
through P (b; its numbers are Table II of the text); 3. the threshold
T of the device (c) and the choice of q (d).  Data: compute()
below (run_19_two_step: load, dilate, sweep_lines, step3_map's definition,
run, two_step, QS; checked against run_19's step value and table.csv) and
docs/charge_states/make_step_value_explained.compute().  check() asserts the
quoted numbers.  Writes step_threshold_figure.png (600 dpi), .pdf (vector)
and .json beside Fig. 7.  Not yet in the manuscript: see
manuscript/revision_1/draft_sec_2_4_4.py.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib                                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402

import run_19_two_step as R                              # noqa: E402

OUT = os.path.join(ROOT, "manuscript", "jjap", "3_methods", "figures")
PNG = os.path.join(OUT, "step_threshold_figure.png")
CACHE = os.path.join(OUT, "step_threshold_figure.json")
DEVICE, W = "sample_451", 2
BANDS = (1, 2, 3)
KEPT_C, TRUE_C, INK = "#0b2f6b", "#d00000", "#111827"
V1_C, V2_C = "#1b9e9e", "#b45309"          # teal / orange as in Fig. 7
BG_C = "#b8b8b8"
GRAY = "#6b7280"
plt.rcParams.update({"font.family": "Arial", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#444444"})


def table_q():
    with open(os.path.join(R.OUT, "table.csv"), newline="",
              encoding="utf-8") as fh:
        return {int(r["setting"].split("±")[1].split()[0]): float(r["q"])
                for r in csv.DictReader(fh)
                if r["method"].startswith("U-Net, then")}


def per_direction(Z, measured):
    """step3_map, one axis at a time: |d| over measured pairs, s, r, and
    the pixels at which the axis is usable."""
    Z = np.asarray(Z, float)
    ref = Z[measured]
    Z = (Z - ref.min()) / np.ptp(ref)
    out = {}
    for ax in (0, 1):                                 # 0: V2, 1: V1
        d = np.diff(Z, axis=ax)
        both = ((measured[1:] & measured[:-1]) if ax == 0 else
                (measured[:, 1:] & measured[:, :-1]))
        s = float(np.median(np.abs(d[both])))
        prev = np.empty_like(d)
        if ax == 0:
            prev[1:], prev[0] = d[:-1], d[0]
        else:
            prev[:, 1:], prev[:, 0] = d[:, :-1], d[:, 0]
        r = np.pad(np.abs(d - prev) / (np.abs(prev) + s),
                   [(0, 1), (0, 0)] if ax == 0 else [(0, 0), (0, 1)])
        ok = (measured & R._neighbour_measured(measured, ax, -1)
              & R._neighbour_measured(measured, ax, 1))
        out[ax] = dict(absd=np.abs(d[both]), s=s, r=r, ok=ok)
    return out


def compute():
    from csdrecon.ml import grid_train
    from run_7_virtual_gates import model_dir
    net, ck = grid_train.load(os.path.join(R.RUN_DIR, R.CELL,
                                           model_dir(R.RUN_DIR, R.CELL),
                                           "unet.pt"))
    thr = float(ck["threshold"])
    val, test = R.load(net, thr, "validation"), R.load(net, thr, "test")
    tq = table_q()
    curves = {b: [R.run(val, R.two_step, q, b)["f1"] for q in R.QS]
              for b in BANDS}
    chosen = {b: R.QS[int(np.argmax(curves[b]))] for b in BANDS}
    assert all(chosen[b] == tq[b] for b in BANDS), (chosen, tq)
    q = chosen[W]

    i = test["names"].index(DEVICE)
    Y, B, Z, X = test["Y"][i], test["B"][i], test["Z"][i], test["X"][i]
    strip = R.dilate(B, W)
    measured = strip | (X[1] > 0.5)
    kept, Rmap, tested = R.sweep_lines(Z, strip, q, measured)
    P = per_direction(Z, measured)
    r1 = np.where(P[1]["ok"], P[1]["r"], -1.0)
    r2 = np.where(P[0]["ok"], P[0]["r"], -1.0)
    best = np.maximum(r1, r2)
    assert np.allclose(best[tested], Rmap[tested])
    assert np.array_equal(tested, strip & (P[0]["ok"] | P[1]["ok"]))
    T = float(np.quantile(Rmap[tested], q))
    near = R.dilate(Y, 1)
    t = tested
    src = {"V1 only usable": t & P[1]["ok"] & ~P[0]["ok"],
           "V2 only usable": t & P[0]["ok"] & ~P[1]["ok"],
           "both, V1 larger": t & P[0]["ok"] & P[1]["ok"] & (r1 >= r2),
           "both, V2 larger": t & P[0]["ok"] & P[1]["ok"] & (r2 > r1)}
    assert sum(int(m.sum()) for m in src.values()) == int(t.sum())
    per_dev = []
    for k in range(len(test["Y"])):
        s_ = R.dilate(test["B"][k], W)
        m_ = s_ | (test["X"][k, 1] > 0.5)
        _, Rk, tk = R.sweep_lines(test["Z"][k], s_, q, m_)
        per_dev.append(float(np.quantile(Rk[tk], q)))
    return dict(
        device=DEVICE, w=W, q=q, q_by_w={str(b): chosen[b] for b in BANDS},
        QS=list(R.QS), val_f1={str(b): curves[b] for b in BANDS},
        n_val=len(val["Y"]), n_test=len(test["Y"]),
        absd_v1=P[1]["absd"].tolist(), absd_v2=P[0]["absd"].tolist(),
        s_v1=P[1]["s"], s_v2=P[0]["s"],
        step=Rmap[t].tolist(), near=near[t].tolist(), threshold=T,
        n_tested=int(t.sum()), n_kept=int(kept.sum()),
        kept_near=int((kept & near).sum()),
        src={k: [int(m.sum()), int((m & kept).sum())]
             for k, m in src.items()},
        test_thresholds=per_dev)


# =============================================================================
# The figure (user, 2026-12-05, journal layout): three stages, each with a
# bold header and a thin rule (no frames), Okabe-Ito colors, 8-9 pt text at
# the printed width of 15.5 cm (the width of Fig. 7 in the manuscript).
#   1. Tested pixels      (a) the strip around P, + key and two notes
#   2. Step value of P    (b) signal along the V1 sweep, (c) the numbers
#   3. Threshold          (d) all step values of the device, (e) choice of q
# P is the pixel where the teal sweep of Fig. 7(c), (e) crosses the true
# line.  Map, sweep and P numbers: docs/charge_states/
# make_step_value_explained.py (compute(), checked there against run_19);
# histogram and q curves: compute() above.  No number is typed by hand.
# =============================================================================
SV_CACHE = os.path.join(ROOT, "manuscript", "explainers",
                        "step_value_explained.json")
PDF_OUT = PNG.replace(".png", ".pdf")
SEC1_PDF = os.path.join(OUT, "step_tested_pixels.pdf")

# Okabe-Ito
OI_BLUE, OI_SKY, OI_GREEN = "#0072B2", "#56B4E9", "#009E73"
OI_ORANGE, OI_VERM, OI_PURPLE = "#E69F00", "#D55E00", "#CC79A7"
SLATE, LIGHT_SLATE = "#4b5563", "#9ca3af"
V1C, V2C, LINEC, KEEPC = OI_GREEN, OI_ORANGE, OI_VERM, OI_BLUE
MAP_BOTH, MAP_ONE, MAP_NONE, MAP_RAY = "#cfe2f3", "#f8dfa6", "#6b7280", \
    "#e5e7eb"
BGC = "#bdbdbd"


def step_value_data():
    if os.path.exists(SV_CACHE) and "--cached" in sys.argv:
        with open(SV_CACHE) as fh:
            return json.load(fh)
    sys.path.insert(0, os.path.join(ROOT, "docs", "charge_states"))
    import make_step_value_explained as S
    sv = S.compute()
    with open(SV_CACHE, "w") as fh:
        json.dump(sv, fh, indent=1)
    return sv


def check(d, sv):
    """The numbers quoted in the figure request, against the data."""
    r = lambda x, n: round(x, n)
    J, F, V1, V2 = sv["jump"], sv["flat"], sv["P_v1"], sv["P_v2"]
    assert (sv["n_strip"], sv["n_both"], sv["n_one"], sv["n_none"]) == \
        (1353, 949, 284, 120)
    assert [r(1e3 * z, 3) for z in V1["z"]] == [0.002, 0.009, 1.755]
    assert [r(1e3 * z, 3) for z in V2["z"]] == [0.0, 0.009, 1.868]
    assert [r(1e3 * z, 3) for z in F["z"]] == [0.101, 0.032, 0.002]
    assert (r(V1["r"], 2), r(V2["r"], 2), r(F["r"], 2)) == (4.30, 7.19, 0.08)
    assert (r(1e3 * sv["s_v1"], 3), r(1e3 * sv["s_v2"], 3)) == (0.397, 0.248)
    assert r(sv["P_best"], 2) == 7.19
    tt = d["test_thresholds"]
    assert (d["n_tested"], d["n_kept"], d["kept_near"]) == (1233, 493, 434)
    assert (r(d["threshold"], 3), d["q"]) == (0.069, 0.6)
    assert (r(min(tt), 3), r(max(tt), 3), len(tt)) == (0.028, 0.649, 50)
    assert d["n_val"] == 75 and d["q_by_w"] == {"1": 0.6, "2": 0.6,
                                                 "3": 0.7}
    assert int((np.array(d["step"]) == 0).sum()) == 14
    assert np.isclose(sv["threshold"], d["threshold"])


def draw(d, sv):
    """Four panels in three stages (user, 2026-12-05): (a) which pixels are
    tested; (b) the signal along the V1 sweep through P (its numbers are in
    the table of the text, not in the figure); (c) the step values of all
    tested pixels and the threshold; (d) the choice of q."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.collections import PatchCollection
    check(d, sv)
    plt.rcParams.update({"font.family": "Arial", "font.size": 8,
                         "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False,
                         "axes.spines.right": False,
                         "mathtext.fontset": "dejavusans"})
    # section 1 comes from make_step_tested_pixels_ai.py (Illustrator)
    # when its PDF exists; matplotlib then draws sections 2 and 3 only
    sec1_ai = os.path.exists(SEC1_PDF)
    Wf = 15.49 / 2.54                      # inches; width as Fig. 7
    Hf = 4.40 if sec1_ai else 9.05
    fig = plt.figure(figsize=(Wf, Hf))

    def ax_at(x, y, w, h):                  # inches from the bottom left
        return fig.add_axes([x / Wf, y / Hf, w / Wf, h / Hf])

    def header(y, num, text):
        """Stage header: bold title and a thin rule across the figure."""
        fig.text(0.06 / Wf, y / Hf, f"{num}  {text}", fontsize=9,
                 fontweight="bold", color=SLATE, va="bottom")
        fig.add_artist(plt.Line2D([0.06 / Wf, (Wf - 0.06) / Wf],
                                  [(y - 0.05) / Hf] * 2, color=LIGHT_SLATE,
                                  lw=0.6))

    def label(ax, lab):
        """Panel label at the top-left corner, just above the axes."""
        ax.text(0.0, 1.04, f"({lab})", transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="bottom", ha="left")

    def key_item(x, y, draw_mark, text):
        draw_mark(x, y)
        fig.text((x + 0.20) / Wf, y / Hf, text, va="center",
                 linespacing=1.3)

    if not sec1_ai:      # else: Illustrator, see SEC1_PDF
        # ------------------------------------------------------------------
        # 1. which pixels are tested: the strip around P
        # ------------------------------------------------------------------
        header(8.80, "1", "Which pixels are tested")
        m = np.array(sv["zoom_measured"], bool)
        st = np.array(sv["zoom_strip"], bool)
        u1 = np.array(sv["zoom_v1"], bool)
        u2 = np.array(sv["zoom_v2"], bool)
        tr = np.array(sv["zoom_true"], bool)
        nr, nc = m.shape
        ha = 2.0
        wa = ha * nc / nr
        ax_a = ax_at(0.42, 4.78, wa, ha)
        img = np.ones((nr, nc, 3))
        img[m & ~st] = to_rgb(MAP_RAY)
        img[st & u1 & u2] = to_rgb(MAP_BOTH)
        img[st & (u1 ^ u2)] = to_rgb(MAP_ONE)
        img[st & ~(u1 | u2)] = to_rgb(MAP_NONE)
        ax_a.imshow(img, origin="lower", interpolation="nearest")
        for k in range(nc + 1):
            ax_a.axvline(k - 0.5, color="#d1d5db", lw=0.25)
        for k in range(nr + 1):
            ax_a.axhline(k - 0.5, color="#d1d5db", lw=0.25)
        ty, tx = np.nonzero(tr)
        ax_a.add_collection(PatchCollection(
            [Circle((x, y), 0.24) for y, x in zip(ty, tx)], fc=LINEC, ec="none",
            zorder=5))
        py, px = 6, 9                           # P in the zoom (see compute())
        c0 = px - sv["cols"].index(sv["P"][1])  # first pixel of the V1 sweep
        nsw = len(sv["cols"])
        ax_a.add_patch(Rectangle((c0 - 0.5, py - 0.5), nsw, 1, fill=False,
                                 ec=V1C, lw=1.6, zorder=6))
        ax_a.add_patch(Rectangle((px - 0.5, py - 1.5), 1, 3, fill=False,
                                 ec=V2C, lw=1.6, zorder=6))
        ax_a.add_patch(Rectangle((px - 0.5, py - 0.5), 1, 1, fc="#111827",
                                 ec="#111827", zorder=7))
        ax_a.text(px, py, "P", color="white", ha="center", va="center",
                  fontsize=7, fontweight="bold", zorder=8)
        for s_ in ax_a.spines.values():
            s_.set_visible(True)
            s_.set_color(LIGHT_SLATE)
        ax_a.set_xticks([])
        ax_a.set_yticks([])
        ax_a.set_xlabel("$V_1$ \u2192", labelpad=2)
        ax_a.set_ylabel("$V_2$ \u2192", labelpad=2)
        label(ax_a, "b")

        # ------------------------------------------------------------------
        # (a) the concept: the three-pixel window along V1 and along V2 needs
        #     both neighbors measured.  Three real pixels of this device,
        #     each in its 5 x 5 neighborhood: P (both usable), a pixel at the
        #     edge of the strip (only V1), one at a tip (neither).
        # ------------------------------------------------------------------
        def pick(cls):
            """The example of a class nearest to P, with its 5 x 5 window
            inside the zoom; cls: "both", "v1" (only V1), "none"."""
            want = {"both": st & u1 & u2, "v1": st & u1 & ~u2,
                    "none": st & ~u1 & ~u2}[cls]
            c = [(abs(y - py) + abs(x - px), y, x)
                 for y, x in zip(*np.nonzero(want))
                 if 2 <= y < nr - 2 and 2 <= x < nc - 2]
            return min(c)[1:]

        MEAS_C, CROSS_C = "#dfe7f0", "#c0392b"

        def mini(ax, cy, cx, fill, title, sub):
            w5 = m[cy - 2:cy + 3, cx - 2:cx + 3]
            im = np.ones((5, 5, 3))
            im[w5] = to_rgb(MEAS_C)
            ax.imshow(im, origin="lower", interpolation="nearest")
            for k_ in range(6):
                ax.axvline(k_ - 0.5, color="#c4cbd4", lw=0.4)
                ax.axhline(k_ - 0.5, color="#c4cbd4", lw=0.4)
            ax.add_patch(Rectangle((1.5, 1.5), 1, 1, fc=fill, ec="#111827",
                                   lw=1.2, zorder=6))
            ax.text(2, 2, "P" if (cy, cx) == (py, px) else "k", ha="center",
                    va="center", fontsize=7.5, fontweight="bold", zorder=7,
                    color="#111827")
            for (dy, dx), c_, ok_ in (((0, 1), V1C, u1[cy, cx]),
                                      ((1, 0), V2C, u2[cy, cx])):
                # the three-pixel window along this direction
                ax.add_patch(Rectangle((2 - dx - 0.5 + (0.08 if dy else 0),
                                        2 - dy - 0.5 + (0.08 if dx else 0)),
                                       1 + 2 * dx - (0.16 if dy else 0),
                                       1 + 2 * dy - (0.16 if dx else 0),
                                       fill=False, ec=c_, lw=1.5,
                                       ls="-" if ok_ else (0, (2.5, 1.5)),
                                       zorder=8))
                for sg in (-1, 1):              # an unmeasured neighbor: x
                    yy_, xx_ = 2 + sg * dy, 2 + sg * dx
                    if not w5[yy_, xx_]:
                        ax.text(xx_, yy_, "\u2717", ha="center", va="center",
                                fontsize=10, color=CROSS_C, zorder=9,
                                fontfamily="DejaVu Sans", fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(True)
                s_.set_color(LIGHT_SLATE)
            ax.set_title(title, fontsize=8, pad=3, fontweight="bold")
            ax.text(0.5, -0.07, sub, transform=ax.transAxes, ha="center",
                    va="top", fontsize=7.5, linespacing=1.3, color=SLATE,
                    fontfamily="DejaVu Sans")

        ex = {c: pick(c) for c in ("both", "v1", "none")}
        assert ex["both"] == (py, px)            # P itself
        hm = 1.05
        xs_m = [0.55, 2.20, 3.85]
        for (cls, fill, title, sub), x_ in zip(
                (("both", MAP_BOTH, "both directions usable",
                  "V\u2081 \u2713    V\u2082 \u2713"),
                 ("v1", MAP_ONE, "one direction usable",
                  "V\u2081 \u2713    V\u2082 \u2717"),
                 ("none", MAP_NONE, "not tested",
                  "V\u2081 \u2717    V\u2082 \u2717")), xs_m):
            axm = ax_at(x_, 7.24, hm, hm)
            mini(axm, *ex[cls], fill, title, sub)
            if cls == "both":
                label(axm, "a")
                axm.texts[-1].set_position((-0.45, 1.04))
        fig.text(0.55 / Wf, 8.50 / Hf,
                 "A direction is used only if both neighbors of k along it were "
                 "measured (\u2717: not measured).", fontsize=7.5, color=SLATE, va="bottom",
                 fontfamily="DejaVu Sans")
        # key of (a)
        xk_, yk_ = 5.10, 8.00
        for c_, lab, ls_ in ((MEAS_C, "measured", None),
                             ("white", "not\nmeasured", None)):
            fig.add_artist(Rectangle((xk_ / Wf, (yk_ - 0.06) / Hf), 0.12 / Wf,
                                     0.12 / Hf, fc=c_, ec="#c4cbd4", lw=0.6,
                                     transform=fig.transFigure))
            fig.text((xk_ + 0.17) / Wf, yk_ / Hf, lab, fontsize=7.5,
                     va="center", linespacing=1.2)
            yk_ -= 0.30
        # key and notes, in the column right of (a)
        xk, yk = 0.42 + wa + 0.25, 4.78 + ha - 0.02

        def square(c_, filled=True):
            def f(x, y):
                fig.add_artist(Rectangle(
                    (x / Wf, (y - 0.065) / Hf), 0.13 / Wf, 0.13 / Hf,
                    fc=c_ if filled else "none", ec=LIGHT_SLATE if filled else c_,
                    lw=0.5 if filled else 1.4, transform=fig.transFigure))
            return f
        # (user) a short key: no counts (they are in the text), no notes
        yk -= 0.25
        for c_, lab in ((MAP_BOTH, "both directions usable"),
                        (MAP_ONE, "one direction usable"),
                        (MAP_NONE, "not tested"),
                        (MAP_RAY, "ray pixel of Step 1")):
            key_item(xk, yk, square(c_), lab)
            yk -= 0.24
        key_item(xk, yk, lambda x, y: fig.add_artist(Circle(
            ((x + 0.065) / Wf, y / Hf), 0.045 / Wf, fc=LINEC, ec="none",
            transform=fig.transFigure)), "true transition line")
        yk -= 0.24
        key_item(xk, yk, square(V1C, False), "P with neighbors along $V_1$")
        yk -= 0.24
        key_item(xk, yk, square(V2C, False), "P with neighbors along $V_2$")

    # ------------------------------------------------------------------
    # 2. the step value of P: the signal along the V1 sweep (numbers:
    #    table in the text)
    # ------------------------------------------------------------------
    nsw = len(sv["cols"])                  # points on the V1 sweep
    header(4.10, "2", "The step value of one pixel, P")
    ax_b = ax_at(0.62, 2.55, 3.10, 1.25)
    n = np.arange(1, nsw + 1)
    z = 1e3 * np.array(sv["z"])
    ok = np.array(sv["ok"], bool)
    k = sv["jump"]["k"]                     # P's position on the sweep
    ax_b.plot(n, z, "-", color=V1C, lw=1.1)
    ax_b.plot(n[ok], z[ok], "o", color=V1C, ms=4.5, zorder=4)
    ax_b.plot(n[~ok], z[~ok], "o", mfc="white", mec=V1C, mew=1.1, ms=4.5,
              zorder=4)
    ax_b.plot([k], [z[k - 1]], "s", color="#111827", ms=6, zorder=5)
    ax_b.annotate("", (k + 1, z[k]), (k + 1, z[k - 1]),
                  arrowprops=dict(arrowstyle="<->", color=SLATE, lw=0.8,
                                  shrinkA=0, shrinkB=0))
    ax_b.text(k + 1.12, (z[k] + z[k - 1]) / 2, "$d_k$", va="center",
              fontsize=8.5)
    ax_b.annotate("$d_{k-1} \\approx 0$", (k - 0.5, z[k - 1] + 0.03),
                  (k - 1.6, 0.85), fontsize=8, ha="center",
                  arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.6))
    ax_b.set_ylim(-0.25, z.max() * 1.15)
    ax_b.set_xlim(0.5, nsw + 0.5)
    ax_b.set_xticks(n)
    ax_b.set_xticklabels([("P" if j == k else str(j)) for j in n])
    ax_b.set_xlabel("pixel along the $V_1$ sweep")
    ax_b.set_ylabel("signal $Z$ (10$^{-3}$)")
    label(ax_b, "c")
    # key of (b)
    xk, yk = 4.25, 3.62
    key_item(xk, yk, lambda x, y: fig.add_artist(Circle(
        ((x + 0.065) / Wf, y / Hf), 0.05 / Wf, fc=V1C, ec="none",
        transform=fig.transFigure)), "tested along $V_1$")
    yk -= 0.22
    key_item(xk, yk, lambda x, y: fig.add_artist(Circle(
        ((x + 0.065) / Wf, y / Hf), 0.05 / Wf, fc="white", ec=V1C, lw=1.1,
        transform=fig.transFigure)), "a neighbor along $V_1$\nnot measured")
    yk -= 0.32
    key_item(xk, yk, lambda x, y: fig.add_artist(Rectangle(
        ((x + 0.015) / Wf, (y - 0.05) / Hf), 0.10 / Wf, 0.10 / Hf,
        fc="#111827", ec="none", transform=fig.transFigure)), "pixel P")
    yk -= 0.30
    fig.text(xk / Wf, yk / Hf, "Step values of P and of pixel %d:\n"
             "Table II." % sv["flat"]["k"], va="top", color=SLATE,
             fontsize=7.5, linespacing=1.35)

    # ------------------------------------------------------------------
    # 3. the threshold of the device
    # ------------------------------------------------------------------
    header(1.92, "3", "The threshold of the device")
    ax_c = ax_at(0.62, 0.40, 3.05, 1.22)
    v = np.array(d["step"])
    near = np.array(d["near"], bool)
    T, q = d["threshold"], d["q"]
    pos = v > 0
    bins = np.logspace(np.log10(v[pos].min()), np.log10(v.max()), 42)
    ax_c.hist([v[pos & ~near], v[pos & near]], bins=bins, stacked=True,
              color=[BGC, LINEC], label=["away from true lines",
                                         "within 1 px of a true line"])
    ax_c.set_xscale("log")
    xlo, xhi = bins[0] / 1.15, bins[-1] * 1.3
    ax_c.set_xlim(xlo, xhi)
    ymax = ax_c.get_ylim()[1] * 1.18        # room for the T label
    ax_c.set_ylim(0, ymax)
    ax_c.axvspan(T, xhi, color=KEEPC, alpha=0.07, lw=0)
    ax_c.axvline(T, color="#111827", ls="--", lw=0.9)
    ax_c.set_xlabel("step value of a tested pixel")
    ax_c.set_ylabel("number of pixels")
    cb = ax_c.twinx()
    cb.spines["right"].set_visible(True)
    vs = np.sort(v[pos])
    frac = (np.arange(1, len(vs) + 1) + (~pos).sum()) / len(v)
    cb.plot(vs, frac, color=KEEPC, lw=1.2)
    # the level q, from T to the cumulative-fraction axis
    cb.plot([T, xhi], [q, q], color=KEEPC, ls=":", lw=0.9)
    cb.set_ylim(0, 1.0 * 1.18)
    cb.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.tick_params(axis="y", colors=KEEPC)
    cb.set_ylabel("cumulative fraction", color=KEEPC)
    cb.text(xhi / 1.08, q + 0.025, f"q = {q:.1f}", color=KEEPC,
            fontsize=7.5, va="bottom", ha="right")
    ax_c.text(T * 1.10, ymax * 0.95, f"T = {T:.3f}", fontsize=8,
              va="top", fontweight="bold")
    pv = sv["P_best"]
    ax_c.annotate("P", (pv, 1), (pv, ymax * 0.30), ha="center",
                  fontsize=8, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color="#111827",
                                  lw=0.8))
    tt = d["test_thresholds"]
    # in the gap between the two groups, below the cumulative curve
    ax_c.text(0.106, ymax * 0.44,
              f"kept: {d['n_kept']}/{d['n_tested']}\n"
              f"{d['kept_near']} near a line\n"
              f"{len(tt)} test devices:\n"
              f"T = {min(tt):.3f}\u2013{max(tt):.3f}",
              fontsize=7, va="top", color=SLATE, linespacing=1.3,
              bbox=dict(facecolor="white", alpha=0.92, edgecolor="none",
                        pad=2))
    ax_c.legend(frameon=False, fontsize=7.5, loc="lower left",
                bbox_to_anchor=(0.14, 1.0), ncol=2, handlelength=1.2,
                borderaxespad=0.1, columnspacing=1.0)
    label(ax_c, "d")

    ax_d = ax_at(4.75, 0.40, Wf - 4.75 - 0.12, 1.22)
    cw = {"1": OI_SKY, "2": OI_BLUE, "3": OI_PURPLE}
    for b_, f in d["val_f1"].items():
        ax_d.plot(d["QS"], f, "o-", ms=2.5, lw=0.9, color=cw[b_],
                  label=f"w = {b_} px")
        ax_d.plot(d["q_by_w"][b_], max(f), "o", ms=7.5, mfc="none",
                  mec=cw[b_], mew=1.2)
    ax_d.set_xlabel("quantile level q")
    ax_d.set_ylabel("mean F1@1\n(validation)")
    ax_d.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_d.legend(frameon=False, fontsize=7.5, loc="lower left",
                handlelength=1.2)
    label(ax_d, "e")

    if not sec1_ai:
        fig.savefig(PNG, dpi=600)
        fig.savefig(PDF_OUT)
        plt.close(fig)
        return
    # stack the two vector parts: Illustrator section 1 on top
    import pymupdf
    low = PDF_OUT.replace(".pdf", "_sections23.pdf")
    fig.savefig(low)
    plt.close(fig)
    top, bot = pymupdf.open(SEC1_PDF), pymupdf.open(low)
    wt, ht = top[0].rect.width, top[0].rect.height
    wb, hb = bot[0].rect.width, bot[0].rect.height
    assert abs(wt - wb) < 0.05, (wt, wb)     # same width, no scaling
    out = pymupdf.open()
    pg = out.new_page(width=wb, height=ht + hb)
    pg.show_pdf_page(pymupdf.Rect(0, 0, wb, ht), top, 0)
    pg.show_pdf_page(pymupdf.Rect(0, ht, wb, ht + hb), bot, 0)
    out.save(PDF_OUT)
    pg.get_pixmap(dpi=600).save(PNG)
    out.close(); top.close(); bot.close()
    os.remove(low)
    # copies for the user, next to the draft (refreshed on every run)
    import shutil
    acc = os.path.join(ROOT, "manuscript", "revision_1", "Fig8_vector")
    os.makedirs(acc, exist_ok=True)
    with pymupdf.open(PDF_OUT) as full:
        with open(os.path.join(acc, "Fig8_full.svg"), "w",
                  encoding="utf-8") as fh:
            fh.write(full[0].get_svg_image(text_as_path=True))
    for src, dst in ((PDF_OUT, "Fig8_full.pdf"), (PNG, "Fig8_full.png"),
                     (SEC1_PDF, "Fig8_section1.pdf")):
        shutil.copy2(src, os.path.join(acc, dst))
    for ext in ("ai", "svg"):
        shutil.copy2(SEC1_PDF[:-3] + ext,
                     os.path.join(acc, "Fig8_section1." + ext))


def main():
    os.makedirs(OUT, exist_ok=True)
    if "--cached" in sys.argv and os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as fh:
            d = json.load(fh)
    else:
        d = compute()
        with open(CACHE, "w", encoding="utf-8") as fh:
            json.dump(d, fh)
    sv = step_value_data()
    draw(d, sv)
    print("wrote", PNG, "and", PDF_OUT)


if __name__ == "__main__":
    main()
