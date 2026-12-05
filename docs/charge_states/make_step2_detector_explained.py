"""Step 2's detector from scratch: step value, s, threshold and q.

    python docs/charge_states/make_step2_detector_explained.py

Writes manuscript/explainers/step2_detector_explained.pdf (+ .json with the
numbers of the new page on s).  Merges step_value_explained.pdf and
q_quantile_explained.pdf (their scripts' page functions and cached numbers
are reused, so run those first) and adds a page on s, computed here with
the study's own code (run_19_two_step.step3_map's definition) on the Fig. 7
device (sample_451) at half-width w = 2 px.  For the user (2026-12-05).
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib                                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages     # noqa: E402

import make_q_quantile_explained as Q                    # noqa: E402
import make_step_value_explained as S                    # noqa: E402
import run_19_two_step as R                              # noqa: E402

OUT_DIR = S.OUT_DIR
PDF = os.path.join(OUT_DIR, "step2_detector_explained.pdf")
CACHE = os.path.join(OUT_DIR, "step2_detector_explained.json")
INK, GRAY, BLUE, RED, TEAL = S.INK, S.GRAY, S.BLUE, S.RED, S.TEAL


def compute_s():
    """|d| over the measured neighbor pairs along each direction, exactly
    as step3_map takes its median (Z scaled over the measured pixels)."""
    from csdrecon.ml import grid_train
    from run_7_virtual_gates import model_dir
    net, ck = grid_train.load(os.path.join(R.RUN_DIR, R.CELL,
                                           model_dir(R.RUN_DIR, R.CELL),
                                           "unet.pt"))
    test = R.load(net, float(ck["threshold"]), "test")
    i = test["names"].index(S.DEVICE)
    B, Z, X = test["B"][i], np.asarray(test["Z"][i], float), test["X"][i]
    strip = R.dilate(B, S.W)
    measured = strip | (X[1] > 0.5)
    ref = Z[measured]
    Zs = (Z - ref.min()) / np.ptp(ref)
    out = {}
    for ax, name in ((1, "v1"), (0, "v2")):
        d = np.diff(Zs, axis=ax)
        both = ((measured[1:] & measured[:-1]) if ax == 0 else
                (measured[:, 1:] & measured[:, :-1]))
        a = np.abs(d[both])
        out[name] = dict(absd=a.tolist(), median=float(np.median(a)),
                         mean=float(a.mean()), n=int(a.size))
    out["n_measured"] = int(measured.sum())
    out["n_pixels"] = int(measured.size)
    out["n_strip"] = int(strip.sum())
    return out


# ---- page numbering: the reused pages carry their own numbers -------------
N = [0]


def renumber(title):
    N[0] += 1
    return "%d.  %s" % (N[0], re.sub(r"^(\d+|x)\.\s+", "", title))


_s_page, _q_page = S.page, Q.page
S.page = lambda pdf, title, *a: _s_page(pdf, renumber(title), *a)
Q.page = lambda pdf, title, *a, **k: _q_page(pdf, renumber(title), *a, **k)


def p_s(pdf, e, sv):
    def draw(fig, top):
        for j, (name, lab) in enumerate((("v1", "$V_{1}$"),
                                         ("v2", "$V_{2}$"))):
            x = e[name]
            a_ = np.array(x["absd"]) * 1e3
            ax = fig.add_axes([0.12, top - 0.20 - j * 0.255, 0.80, 0.18])
            pos = a_[a_ > 0]
            bins = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 60)
            ax.hist(pos, bins=bins, color="#9db8e0")
            ax.set_xscale("log")
            ax.axvline(x["median"] * 1e3, color=INK, ls="--", lw=1)
            ax.axvline(x["mean"] * 1e3, color=RED, ls=":", lw=1)
            yl = ax.get_ylim()[1]
            ax.text(x["median"] * 1e3 * 0.9, yl * 0.95,
                    "median = s = %.3f" % (x["median"] * 1e3), ha="right",
                    va="top", fontsize=8.5)
            ax.text(x["mean"] * 1e3 * 1.1, yl * 0.95,
                    "mean = %.3f" % (x["mean"] * 1e3), ha="left", va="top",
                    fontsize=8.5, color=RED)
            ax.set_xlabel("|change| between two measured neighbors along "
                          + lab + "   ($10^{-3}$, log scale)")
            ax.set_ylabel("number of pairs")
            ax.set_title("along %s: %d pairs of measured neighbors"
                         % (lab, x["n"]), fontsize=9)
        r_no_s = abs(sv["jump"]["d"] - sv["jump"]["d_prev"]) / abs(
            sv["jump"]["d_prev"])
        fig.text(0.10, top - 0.54,
                 "Why s is needed, with the jump pixel of page 4: the change "
                 "before it is only %+.3f.\nWithout s, r = %.3f / %.3f = %.0f;"
                 "  with s, r = %.3f / %.3f = %.2f.\nWithout s, a pixel whose "
                 "previous change is close to zero by chance (noise) would "
                 "get an\nenormous step value. s sets a floor: r becomes "
                 "“the jump in units of a typical change”."
                 % (1e3 * sv["jump"]["d_prev"], 1e3 * sv["jump"]["num"],
                    1e3 * abs(sv["jump"]["d_prev"]), r_no_s,
                    1e3 * sv["jump"]["num"], 1e3 * sv["jump"]["den"],
                    sv["jump"]["r"]), fontsize=9.5, va="top",
                 linespacing=1.45)
    S.page(pdf, "x.  What s is and how it is found", [
        "s = the median of |d| over all pairs of neighboring pixels that "
        "were BOTH measured,\ncomputed separately along $V_{1}$ and along "
        "$V_{2}$, on each device from its own data.",
        "So s is the size of a typical change from one pixel to the next "
        "on that device:\nmost pairs lie on the smooth background, so s "
        "measures the background, not the lines.",
        "Median, not mean: the few big jumps at the lines pull the mean "
        "up (red), the median hardly moves.",
        "Measured pixels here: the strip and the ray pixels of Step 1 "
        "(%d of %d on this device)." % (e["n_measured"], e["n_pixels"]),
        "s is not a setting: nothing is chosen. The signal is first "
        "rescaled to 0–1 over the measured\npixels; r does not depend on "
        "this scale, since numerator and denominator scale together."],
        draw)


def p_recipe(pdf, sv, qd):
    def draw(fig, top):
        box = dict(boxstyle="round,pad=0.8", fc="#f3f6fb", ec="#9db8e0")
        steps = [
            "For each tested pixel k and each direction ($V_{1}$, $V_{2}$) "
            "whose two neighbors were measured:",
            "      $d_{k-1}$ = $Z_{k}$ − $Z_{k-1}$,    $d_{k}$ = $Z_{k+1}$ "
            "− $Z_{k}$,    $r_{k}$ = |$d_{k}$ − $d_{k-1}$| / "
            "(|$d_{k-1}$| + s)",
            "      s = median of |d| over all measured neighbor pairs along "
            "that direction (this device)",
            "Step value of the pixel = the larger of its (one or two) "
            "directions.",
            "Threshold T = the q-quantile of the step values of all tested "
            "pixels of this device.",
            "Keep the pixel if its step value > T.",
            "q: the only setting; chosen once per half-width on the "
            "validation devices (q = %s, %s, %s\nat w = 1, 2, 3 px)."
            % (qd["q_by_band"]["1"], qd["q_by_band"]["2"],
               qd["q_by_band"]["3"])]
        fig.text(0.10, top - 0.02, "\n\n".join(steps), fontsize=10,
                 va="top", bbox=box, linespacing=1.35)
        rows = [("quantity", "set by", "Fig. 7 device, w = 2 px"),
                ("s along $V_{1}$ / $V_{2}$", "computed (median)",
                 "%.3f / %.3f  ($10^{-3}$)" % (1e3 * sv["s_v1"],
                                              1e3 * sv["s_v2"])),
                ("q", "chosen on validation", "%.1f" % qd["q"]),
                ("threshold T", "computed (quantile)",
                 "%.3f" % qd["threshold"]),
                ("tested / kept pixels", "",
                 "%d / %d" % (qd["n_tested"], qd["n_kept"])),
                ("kept pixels within 1 px of a true line", "",
                 "%d of %d" % (qd["kept_near_line"], qd["n_kept"]))]
        y = top - 0.36
        for j, (a_, b_, c_) in enumerate(rows):
            wt = "bold" if j == 0 else "normal"
            fig.text(0.10, y, a_, fontsize=9.5, fontweight=wt)
            fig.text(0.47, y, b_, fontsize=9.5, fontweight=wt)
            fig.text(0.70, y, c_, fontsize=9.5, fontweight=wt)
            y -= 0.028
    S.page(pdf, "x.  The whole rule on one page", [
        "Two numbers are computed on each device from its own data: s "
        "and the threshold T.",
        "One number is chosen once, on the validation devices: q.",
        "Nothing is tuned on the test devices."], draw)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(S.CACHE) as fh:
        sv = json.load(fh)
    with open(Q.CACHE, encoding="utf-8") as fh:
        qd = json.load(fh)
    if "--cached" in sys.argv and os.path.exists(CACHE):
        with open(CACHE) as fh:
            e = json.load(fh)
    else:
        e = compute_s()
        with open(CACHE, "w") as fh:
            json.dump(e, fh)
    # the two medians must be the s of the step-value explainer
    assert np.isclose(e["v1"]["median"], sv["s_v1"])
    assert np.isclose(e["v2"]["median"], sv["s_v2"])
    assert sv["q"] == qd["q"] and np.isclose(sv["threshold"],
                                             qd["threshold"])
    q, keep = qd["q"], 100 * qd["n_kept"] / qd["n_tested"]
    tt = np.array(qd["test_thresholds"])
    with PdfPages(PDF) as pdf:
        S.PDF_ = pdf
        S.p1(sv)
        S.p2(sv)
        p_s(pdf, e, sv)
        S.p3(sv)
        S.p4(sv)
        S.p5(sv)
        Q.page(pdf, "1. The threshold: what a q-quantile is", [
            "Sort the step values of all tested pixels of the device.",
            "The q-quantile T is the value below which a fraction q of "
            "them lie (q = 0.6: 60 % below, 40 % above).",
            "Step 2 keeps the pixels above it: the top 1 − q of the tested "
            "pixels.",
            "It is a rank, not a fixed number: \"keep the top 40 %\", "
            "not \"keep everything above 0.5\"."], Q.p_toy)
        Q.page(pdf, "2. The threshold on a real device", [
            "Each device gets its own threshold, computed from its own "
            "step values.",
            "Fig. 7 device: threshold %.3f; %d of %d tested pixels kept "
            "(%.0f %%, close to 1 − q = %.0f %%)."
            % (qd["threshold"], qd["n_kept"], qd["n_tested"], keep,
               100 * (1 - q)),
            "Pixels on a line (red) have large step values; the rest pile "
            "up at small values.",
            "Same q, %d test devices: the threshold number ranges from "
            "%.3f to %.3f." % (len(tt), tt.min(), tt.max())],
            Q.make_p_device(qd))
        Q.page(pdf, "3. How q was chosen", [
            "q is the only setting. It was tried at %d values, 0.3 to 0.98."
            % len(qd["QS"]),
            "For each, Step 2 ran on the %d validation devices; the q with "
            "the best mean F1@1 was kept." % qd["n_val"],
            "Result: q = %s (w = 1 px), %s (w = 2 px), %s (w = 3 px), as "
            "in table.csv." % (qd["q_by_band"]["1"], qd["q_by_band"]["2"],
                               qd["q_by_band"]["3"]),
            "The %d test devices were never used to choose q."
            % qd["n_test"]], Q.make_p_choose(qd))
        p_recipe(pdf, sv, qd)
    print(PDF, N[0], "pages")
    print({k: (e[k]["median"], e[k]["mean"], e[k]["n"]) for k in
           ("v1", "v2")}, e["n_measured"])


if __name__ == "__main__":
    main()
