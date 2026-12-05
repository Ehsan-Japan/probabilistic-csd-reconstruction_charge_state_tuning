"""What is the step value of a pixel?  A from-scratch explainer PDF.

    python docs/charge_states/make_step_value_explained.py

Writes manuscript/explainers/step_value_explained.pdf (+ .json with every
number it shows).  For the user (2026-12-05), who asked what "the step value
is taken along each gate direction in which both neighbors of the pixel were
measured" (Sec. 2.4.2) means.

Everything is computed with the study's own code (scripts/run_19_two_step.py:
load, dilate, sweep_lines, _neighbour_measured) on the Fig. 7 device
(sample_451) at half-width w = 2 px, and the per-direction values computed
here are checked against run_19's step3_map.  Array axis 0 is V2 (rows),
axis 1 is V1 (columns), as in make_step_decision_figure.py.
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
from matplotlib.backends.backend_pdf import PdfPages     # noqa: E402
from matplotlib.patches import Rectangle                 # noqa: E402

import run_19_two_step as R                              # noqa: E402
from csdrecon.ml import grid_train                       # noqa: E402
from run_7_virtual_gates import model_dir               # noqa: E402

OUT_DIR = os.path.join(ROOT, "manuscript", "explainers")
PDF = os.path.join(OUT_DIR, "step_value_explained.pdf")
CACHE = os.path.join(OUT_DIR, "step_value_explained.json")
DEVICE, W = "sample_451", 2
CUT_ROWS, CUT_COL = (9, 21), 30          # the Fig. 7 sweeps
INK, GRAY = "#111827", "#6b7280"
TEAL, ORANGE, RED, BLUE = "#1b9e9e", "#b45309", "#d00000", "#0b2f6b"
LIGHT = "#bfd3f8"
plt.rcParams.update({"font.family": "Arial", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def compute():
    with open(os.path.join(R.OUT, "table.csv"), newline="",
              encoding="utf-8") as fh:
        q = float(next(r for r in csv.DictReader(fh)
                       if r["setting"] == f"band ±{W} px")["q"])
    net, ck = grid_train.load(os.path.join(R.RUN_DIR, R.CELL,
                                           model_dir(R.RUN_DIR, R.CELL),
                                           "unet.pt"))
    test = R.load(net, float(ck["threshold"]), "test")
    i = test["names"].index(DEVICE)
    Y, B, Z, X = test["Y"][i], test["B"][i], test["Z"][i], test["X"][i]
    strip = R.dilate(B, W)
    measured = strip | (X[1] > 0.5)
    kept, Rmap, tested = R.sweep_lines(Z, strip, q, measured)
    thr = float(np.quantile(Rmap[tested], q))

    ref = np.asarray(Z, float)[measured]
    Zs = (np.asarray(Z, float) - ref.min()) / np.ptp(ref)

    per = {}
    for ax in (0, 1):                      # 0: along V2, 1: along V1
        d = np.diff(Zs, axis=ax)
        b = np.empty_like(d)
        if ax == 0:
            b[1:], b[0] = d[:-1], d[0]
            both = measured[1:] & measured[:-1]
        else:
            b[:, 1:], b[:, 0] = d[:, :-1], d[:, 0]
            both = measured[:, 1:] & measured[:, :-1]
        s = float(np.median(np.abs(d[both])))
        r = np.pad(np.abs(d - b) / (np.abs(b) + s),
                   [(0, 1), (0, 0)] if ax == 0 else [(0, 0), (0, 1)])
        ok = (measured & R._neighbour_measured(measured, ax, -1)
              & R._neighbour_measured(measured, ax, 1))
        per[ax] = dict(d=d, r=r, ok=ok, s=s)
    # check against the study's detector: the larger of the usable
    # directions is run_19's step value, and "tested" = some direction ok
    best = np.maximum(np.where(per[0]["ok"], per[0]["r"], -1),
                      np.where(per[1]["ok"], per[1]["r"], -1))
    t = tested
    assert np.allclose(best[t], Rmap[t]), "step value differs from run_19"
    assert np.array_equal(t, strip & (per[0]["ok"] | per[1]["ok"]))

    # the teal sweep of Fig. 7: along V1, through the true-line pixel
    t0 = next(k for k in range(*CUT_ROWS) if Y[k, CUT_COL])
    lo = hi = CUT_COL
    while lo - 1 >= 0 and measured[t0, lo - 1]:
        lo -= 1
    while hi + 1 < Z.shape[1] and measured[t0, hi + 1]:
        hi += 1
    cc = np.arange(lo, hi + 1)
    zrow = Zs[t0, cc]
    rrow = per[1]["r"][t0, cc]
    okrow = per[1]["ok"][t0, cc]
    k_jump = int(np.argmax(np.where(okrow, rrow, -1)))
    smooth = [k for k in range(len(cc)) if okrow[k]]
    k_flat = int(min(smooth, key=lambda k: rrow[k]))

    def triplet(k):
        z = [float(zrow[k - 1]), float(zrow[k]), float(zrow[k + 1])]
        dm, dk = z[1] - z[0], z[2] - z[1]
        s = per[1]["s"]
        return dict(k=k + 1, z=z, d_prev=dm, d=dk, num=abs(dk - dm),
                    den=abs(dm) + s, r=abs(dk - dm) / (abs(dm) + s))

    # a pixel with both directions usable, on the teal sweep if possible
    both_ok = per[0]["ok"] & per[1]["ok"] & strip
    cand = [(t0, int(c)) for c in cc if both_ok[t0, c]]
    P = max(cand, key=lambda p: best[p]) if cand else None
    pa, pb = P

    def trip2(ax):
        if ax == 1:
            z = [float(Zs[pa, pb - 1]), float(Zs[pa, pb]),
                 float(Zs[pa, pb + 1])]
        else:
            z = [float(Zs[pa - 1, pb]), float(Zs[pa, pb]),
                 float(Zs[pa + 1, pb])]
        return dict(z=z, r=float(per[ax]["r"][pa, pb]), s=per[ax]["s"])

    n_both = int((strip & per[0]["ok"] & per[1]["ok"]).sum())
    n_one = int((strip & (per[0]["ok"] ^ per[1]["ok"])).sum())
    n_none = int((strip & ~(per[0]["ok"] | per[1]["ok"])).sum())
    return dict(
        device=DEVICE, w=W, q=q, threshold=thr,
        row=int(t0), cols=cc.tolist(), z=zrow.tolist(), r=rrow.tolist(),
        ok=okrow.tolist(), true=Y[t0, cc].astype(int).tolist(),
        kept=kept[t0, cc].astype(int).tolist(),
        s_v1=per[1]["s"], s_v2=per[0]["s"],
        jump=triplet(k_jump), flat=triplet(k_flat),
        P=[int(pa), int(pb)], P_v1=trip2(1), P_v2=trip2(0),
        P_best=float(best[P]),
        n_strip=int(strip.sum()), n_both=n_both, n_one=n_one,
        n_none=n_none, n_tested=int(tested.sum()),
        zoom_measured=measured[pa - 6:pa + 7, pb - 9:pb + 10]
        .astype(int).tolist(),
        zoom_v1=per[1]["ok"][pa - 6:pa + 7, pb - 9:pb + 10]
        .astype(int).tolist(),
        zoom_v2=per[0]["ok"][pa - 6:pa + 7, pb - 9:pb + 10]
        .astype(int).tolist(),
        zoom_strip=strip[pa - 6:pa + 7, pb - 9:pb + 10].astype(int).tolist(),
        zoom_true=Y[pa - 6:pa + 7, pb - 9:pb + 10].astype(int).tolist())


# ---- layout ----------------------------------------------------------------
def page(pdf, title, bullets, draw):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.945, title, fontsize=16, fontweight="bold", color=INK)
    y = 0.905
    for b in bullets:
        fig.text(0.09, y, "•", fontsize=10.5, color=INK, va="top")
        fig.text(0.115, y, b, fontsize=10.5, color=INK, va="top",
                 linespacing=1.4)
        y -= 0.026 * (1 + b.count("\n")) + 0.008
    draw(fig, y - 0.02)
    pdf.savefig(fig)
    plt.close(fig)


def sweep_axes(fig, top, h=0.26):
    return fig.add_axes([0.12, top - h, 0.80, h])


def p1(d):
    def draw(fig, top):
        a = sweep_axes(fig, top)
        n = np.arange(1, len(d["z"]) + 1)
        zz = 1e3 * np.array(d["z"])
        a.plot(n, zz, "-", color=TEAL, lw=1)
        a.plot(n, zz, "o", color=TEAL, ms=5)
        for k, tr in enumerate(d["true"]):
            if tr:
                a.axvspan(k + 0.5, k + 1.5, color=RED, alpha=0.12, lw=0)
                a.text(k + 1, max(zz) * 1.02, "true line", color=RED,
                       ha="center", fontsize=8.5)
        a.set_xlabel("pixel number along the sweep ($V_{1}$ increasing)")
        a.set_ylabel("charge-sensor signal Z ($10^{-3}$)")
        a.set_xticks(n)
        fig.text(0.12, top - 0.31, "The teal sweep of Fig. 7(c, e): one row "
                 f"of the strip, {len(n)} measured pixels.", fontsize=9,
                 color=GRAY)
    page(PDF_, "1.  A sweep is a list of numbers",
         ["A local sweep steps one gate voltage, pixel by pixel, and records "
          "the charge-sensor\nsignal Z at each pixel.",
          "Between transition lines the signal changes slowly and smoothly.",
          "Where the sweep crosses a transition line, the signal jumps.",
          "The detector has to find that jump automatically, pixel by "
          "pixel.  The “step value”\nis the number it computes "
          "for each pixel to decide this."], draw)


def p2(d):
    def draw(fig, top):
        a = sweep_axes(fig, top)
        z = 1e3 * np.array(d["z"])
        dz = np.diff(z)
        a.bar(np.arange(1, len(dz) + 1) + 0.5, dz, width=0.6, color=TEAL)
        a.axhline(0, color=GRAY, lw=0.6)
        a.set_xlabel("between pixel k and pixel k+1")
        a.set_ylabel("change $d_k = Z_{k+1} - Z_k$  ($10^{-3}$)")
        a.set_xticks(np.arange(1, len(z) + 1))
        fig.text(0.12, top - 0.31, "Each bar is the change from one pixel "
                 "to the next along the same sweep as page 1.", fontsize=9,
                 color=GRAY)
    page(PDF_, "2.  Look at the changes, not the values",
         ["The raw value Z depends on the sensor's offset and gain, so a "
          "fixed level means nothing.",
          "Instead, take the change from each pixel to the next:  "
          "$d_{k}$ = $Z_{k+1}$ − $Z_{k}$.",
          "On the smooth background, consecutive changes are almost "
          "equal (same slope).",
          "At the transition line, one change is suddenly much larger "
          "than the one before it."], draw)


def p3(d):
    def draw(fig, top):
        J, F = d["jump"], d["flat"]
        rows = [("", "at the jump", "on the smooth part"),
                ("pixel k (number on page 1)", f"{J['k']}", f"{F['k']}"),
                ("$Z_{k-1}$,  $Z_{k}$,  $Z_{k+1}$",
                 ",  ".join(f"{1e3*v:.3f}" for v in J["z"]),
                 ",  ".join(f"{1e3*v:.3f}" for v in F["z"])),
                ("change before:  $d_{k-1}$ = $Z_{k}$ − "
                 "$Z_{k-1}$", f"{1e3*J['d_prev']:+.3f}",
                 f"{1e3*F['d_prev']:+.3f}"),
                ("change after:  $d_{k}$ = $Z_{k+1}$ − $Z_{k}$",
                 f"{1e3*J['d']:+.3f}", f"{1e3*F['d']:+.3f}"),
                ("|$d_{k}$ − $d_{k-1}$|", f"{1e3*J['num']:.3f}",
                 f"{1e3*F['num']:.3f}"),
                ("|$d_{k-1}$| + s", f"{1e3*J['den']:.3f}",
                 f"{1e3*F['den']:.3f}"),
                ("step value $r_{k}$", f"{J['r']:.2f}", f"{F['r']:.2f}")]
        y = top
        for j, (a_, b_, c_) in enumerate(rows):
            wt = "bold" if j in (0, len(rows) - 1) else "normal"
            fig.text(0.10, y, a_, fontsize=9.5, color=INK, fontweight=wt)
            fig.text(0.56, y, b_, fontsize=9.5, color=RED if j else INK,
                     fontweight=wt, ha="center")
            fig.text(0.82, y, c_, fontsize=9.5, color=TEAL if j else INK,
                     fontweight=wt, ha="center")
            y -= 0.027
        fig.text(0.10, y + 0.012, "All Z, d and s in units of $10^{-3}$ "
                 "(r does not depend on the unit).\n"
                 f"s = {1e3*d['s_v1']:.3f}: the median of |d| "
                 "over all measured neighbor pairs along $V_{1}$ on this "
                 "device; it stops r from\nblowing up when the change before "
                 "is almost zero.", fontsize=8.5, color=GRAY, va="top",
                 linespacing=1.4)
        a = fig.add_axes([0.12, y - 0.30, 0.80, 0.22])
        n = np.arange(1, len(d["r"]) + 1)
        r = np.array(d["r"])
        ok = np.array(d["ok"], bool)
        a.bar(n[ok], r[ok], width=0.6,
              color=[BLUE if v > d["threshold"] else "#b8b8b8"
                     for v in r[ok]])
        a.set_yscale("log")
        a.axhline(d["threshold"], ls="--", color=INK, lw=0.9)
        a.text(n[-1] + 0.45, d["threshold"] * 1.1,
               f"threshold of this device = {d['threshold']:.3f}",
               fontsize=8, va="bottom", ha="right")
        for k, v in zip(n[ok], r[ok]):
            a.text(k, v * 1.12, f"{v:.2f}", ha="center", fontsize=8)
        a.set_xticks(n)
        a.set_xlabel("pixel number along the sweep")
        a.set_ylabel("step value $r_{k}$")
        for k in n[~ok]:
            a.text(k, d["threshold"] * 0.5, "not\ntested", fontsize=7,
                   ha="center", va="top", color=GRAY)
        kept = [int(k) for k, v in zip(n[ok], r[ok]) if v > d["threshold"]]
        jump = d["jump"]["k"]
        others = [k for k in kept if k != jump]
        fig.text(0.10, y - 0.355,
                 f"Note: the jump is at pixel {jump} only, but pixels "
                 f"{', '.join(map(str, others))} also lie above this "
                 "device's threshold and are kept.\nThe threshold is the "
                 f"q-quantile of all tested step values (q = {d['q']:.1f}, "
                 f"Sec. 2.4.3), so about {100 * (1 - d['q']):.0f} % of the "
                 "tested pixels are kept,\neven where the signal is "
                 "smooth: the side effect of the quantile rule noted "
                 "before.", fontsize=9, color=RED, va="top",
                 linespacing=1.4)
    page(PDF_, "3.  The step value: one change against the one before",
         ["“Three pixels in a line”: to judge pixel k we need "
          "the change before it (from k−1 to k) and\nthe change after "
          "it (from k to k+1).  So pixels k−1, k and k+1 are used, "
          "nothing else.",
          "$r_{k}$ = |$d_{k}$ − $d_{k-1}$| / "
          "(|$d_{k-1}$| + s).   Same slope before and after  "
          "→  $r_{k}$ ≈ 0.   Sudden jump  →  $r_{k}$ large.",
          "Below: the numbers for the pixel where this sweep jumps and for "
          "a pixel on the smooth part.",
          "Bottom: $r_{k}$ for every pixel of the sweep.  Pixels above the "
          "dashed threshold (Sec. 2.4.3) are kept\n(dark blue).  The two "
          "end pixels have no measured neighbor on one side: not tested."],
         draw)


def p4(d):
    def draw(fig, top):
        a = fig.add_axes([0.10, top - 0.36, 0.42, 0.34])
        m = np.array(d["zoom_measured"])
        tr = np.array(d["zoom_true"])
        H, Wd = m.shape
        a.imshow(np.where(m, 1.0, 0.0), cmap="Blues", vmin=0, vmax=3.5,
                 origin="lower", extent=(-0.5, Wd - 0.5, -0.5, H - 0.5))
        yy, xx = np.nonzero(tr)
        a.plot(xx, yy, ".", color=RED, ms=5)
        cy, cx = 6, 9                                   # P in the zoom
        for (dy, dx), c in (((0, -1), TEAL), ((0, 1), TEAL),
                            ((-1, 0), ORANGE), ((1, 0), ORANGE)):
            a.add_patch(Rectangle((cx + dx - 0.5, cy + dy - 0.5), 1, 1,
                                  fill=False, ec=c, lw=2))
        a.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1, 1, fc="#000",
                              ec="#000", alpha=0.85))
        a.text(cx, cy, "P", color="w", ha="center", va="center",
               fontsize=8, fontweight="bold")
        a.set_xticks([])
        a.set_yticks([])
        a.set_xlabel("$V_{1}$ →")
        a.set_ylabel("$V_{2}$ →")
        a.set_title("blue: measured pixels;  red dots: true line",
                    fontsize=8.5)
        V1, V2 = d["P_v1"], d["P_v2"]
        x0 = 0.57
        lines = [("along $V_{1}$ (teal: left, P, right)", TEAL),
                 ("   Z = " + ",  ".join(f"{1e3*v:.3f}" for v in V1["z"])
                  + "  ($10^{-3}$)", INK),
                 (f"   r = {V1['r']:.2f}", INK), ("", INK),
                 ("along $V_{2}$ (orange: below, P, above)", ORANGE),
                 ("   Z = " + ",  ".join(f"{1e3*v:.3f}" for v in V2["z"])
                  + "  ($10^{-3}$)", INK),
                 (f"   r = {V2['r']:.2f}", INK), ("", INK),
                 (f"step value of P = the larger = {d['P_best']:.2f}", INK),
                 (f"threshold of this device = {d['threshold']:.3f}", INK),
                 ("→ P is kept" if d["P_best"] > d["threshold"]
                  else "→ P is dropped", BLUE)]
        y = top - 0.05
        for t, c in lines:
            fig.text(x0, y, t, fontsize=9.5, color=c,
                     fontweight="bold" if t.startswith("step") else "normal")
            y -= 0.025
    page(PDF_, "4.  Two directions: along $V_{1}$ and along $V_{2}$",
         ["The strip is a 2-D patch of measured pixels, so every pixel has "
          "neighbors in two directions:\nleft/right (along $V_{1}$) and "
          "below/above (along $V_{2}$).",
          "The same three-pixel rule is applied in each direction "
          "separately, with its own s.",
          "A line that runs along $V_{1}$ is crossed only by the $V_{2}$ "
          "direction, and vice versa,\nso both are needed to catch lines "
          "of every orientation.",
          "The pixel counts as a step if either direction gives a value "
          "above the threshold\n(the code takes the larger of the two)."],
         draw)


def p5(d):
    def draw(fig, top):
        a = fig.add_axes([0.10, top - 0.40, 0.50, 0.38])
        m = np.array(d["zoom_measured"], bool)
        st = np.array(d["zoom_strip"], bool)
        v1 = np.array(d["zoom_v1"], bool)
        v2 = np.array(d["zoom_v2"], bool)
        H, Wd = m.shape
        img = np.ones((H, Wd, 3))
        col = {"both": (0.75, 0.83, 0.97), "one": (0.99, 0.80, 0.55),
               "none": (0.55, 0.55, 0.55), "ray": (0.85, 0.85, 0.85)}
        cnt = {}
        for y in range(H):
            for x in range(Wd):
                if not m[y, x]:
                    continue
                if not st[y, x]:
                    img[y, x] = col["ray"]
                    continue
                k = ("both" if v1[y, x] and v2[y, x] else
                     "one" if v1[y, x] or v2[y, x] else "none")
                img[y, x] = col[k]
        a.imshow(img, origin="lower", interpolation="nearest")
        for x in np.arange(-0.5, Wd, 1):
            a.axvline(x, color="#e5e7eb", lw=0.4)
        for y in np.arange(-0.5, H, 1):
            a.axhline(y, color="#e5e7eb", lw=0.4)
        a.set_xticks([])
        a.set_yticks([])
        a.set_xlabel("$V_{1}$ →")
        a.set_ylabel("$V_{2}$ →")
        x0, y = 0.64, top - 0.06
        for k, lab in (("both", "both directions usable"),
                       ("one", "one direction usable"),
                       ("none", "no direction usable:\nnot tested"),
                       ("ray", "ray pixel outside the strip\n(measured, "
                        "not tested)")):
            fig.patches.append(Rectangle((x0, y - 0.004), 0.025, 0.016,
                                         transform=fig.transFigure,
                                         fc=col[k], ec="#999"))
            fig.text(x0 + 0.035, y, lab, fontsize=9, va="bottom")
            y -= 0.045
        fig.text(x0, y - 0.01, f"Whole device, {d['n_strip']} strip "
                 f"pixels:\n  both directions: {d['n_both']}\n  one "
                 f"direction: {d['n_one']}\n  none (not tested): "
                 f"{d['n_none']}", fontsize=9, va="top", linespacing=1.5)
        fig.text(0.10, top - 0.46, "White: not measured.  Same region as "
                 "page 4.", fontsize=9, color=GRAY)
    page(PDF_, "5.  Only measured neighbors may be used",
         ["Outside the strip nothing is measured: those pixels have no "
          "signal at all.",
          "If an unmeasured neighbor were used, the detector would see a "
          "jump from a real value\nto nothing and report a step that is "
          "not there.",
          "So a direction is used for a pixel only if BOTH of its "
          "neighbors in that direction were measured.\nThat is the "
          "sentence: “the step value is taken along each gate "
          "direction in which both\nneighbors of the pixel were measured, "
          "so no unmeasured value enters it.”",
          "At the edge of the strip one direction drops out; at its "
          "corners and tips both may drop out,\nand such a pixel is not "
          "tested at all (Sec. 2.4.3)."], draw)


def main():
    global PDF_
    os.makedirs(OUT_DIR, exist_ok=True)
    if "--cached" in sys.argv and os.path.exists(CACHE):
        with open(CACHE) as fh:
            d = json.load(fh)
    else:
        d = compute()
        with open(CACHE, "w") as fh:
            json.dump(d, fh, indent=1)
    with PdfPages(PDF) as PDF_:
        for f in (p1, p2, p3, p4, p5):
            f(d)
    print(PDF)
    print({k: d[k] for k in ("threshold", "s_v1", "s_v2", "P_best",
                             "n_strip", "n_both", "n_one", "n_none",
                             "n_tested")})
    print("jump", d["jump"], "\nflat", d["flat"])


PDF_ = None
if __name__ == "__main__":
    main()
