"""What is the q-quantile threshold of Step 2?  A short explainer PDF.

    python docs/charge_states/make_q_quantile_explained.py

Writes manuscript/explainers/q_quantile_explained.pdf (+ .json with every
number it shows).  For the user (2026-12-05), after the referee's comment A.

Everything is computed with the study's own code (scripts/run_19_two_step.py:
load, sweep_lines, two_step, run, QS), on the Fig. 7 device (sample_451) at
the paper's half-width ±2 px, and the q chosen here is checked to equal
the q in two_step/table.csv.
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

import run_19_two_step as R                              # noqa: E402
from csdrecon.ml import grid_train                       # noqa: E402
from run_7_virtual_gates import model_dir               # noqa: E402

OUT_DIR = os.path.join(ROOT, "manuscript", "explainers")
PDF = os.path.join(OUT_DIR, "q_quantile_explained.pdf")
CACHE = os.path.join(OUT_DIR, "q_quantile_explained.json")
DEVICE, BAND = "sample_451", 2
BANDS = (1, 2, 3)

KEEP_C, DROP_C, LINE_C, INK = "#0b2f6b", "#b8b8b8", "#d00000", "#111827"
plt.rcParams.update({"font.family": "Arial", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def table_q():
    with open(os.path.join(R.OUT, "table.csv"), newline="",
              encoding="utf-8") as fh:
        return {int(r["setting"].split("±")[1].split()[0]): float(r["q"])
                for r in csv.DictReader(fh)
                if r["method"].startswith("U-Net, then")}


def compute():
    net, ck = grid_train.load(os.path.join(R.RUN_DIR, R.CELL,
                                           model_dir(R.RUN_DIR, R.CELL),
                                           "unet.pt"))
    thr = float(ck["threshold"])
    val, test = R.load(net, thr, "validation"), R.load(net, thr, "test")
    tq = table_q()
    # validation curves: mean F1@1 over the validation devices, every q
    curves = {b: [R.run(val, R.two_step, q, b)["f1"] for q in R.QS]
              for b in BANDS}
    chosen = {b: R.QS[int(np.argmax(curves[b]))] for b in BANDS}
    for b in BANDS:
        assert chosen[b] == tq[b], (b, chosen[b], tq[b])
    q = chosen[BAND]
    # the Fig. 7 device: step values of its tested pixels
    i = test["names"].index(DEVICE)
    Y, B, Z, X = test["Y"][i], test["B"][i], test["Z"][i], test["X"][i]
    strip = R.dilate(B, BAND)
    measured = strip | (X[1] > 0.5)
    kept, Rmap, tested = R.sweep_lines(Z, strip, q, measured)
    v = Rmap[tested]
    t_dev = float(np.quantile(v, q))
    near = R.dilate(Y, 1)            # on or next to a true line (F1@1)
    # every test device: its own threshold at the same q
    per_dev = []
    for k in range(len(test["Y"])):
        s_ = R.dilate(test["B"][k], BAND)
        m_ = s_ | (test["X"][k, 1] > 0.5)
        _, Rk, tk = R.sweep_lines(test["Z"][k], s_, q, m_)
        per_dev.append(float(np.quantile(Rk[tk], q)))
    return {"q_by_band": {str(b): chosen[b] for b in BANDS},
            "QS": list(R.QS),
            "val_f1": {str(b): curves[b] for b in BANDS},
            "n_val": len(val["Y"]), "n_test": len(test["Y"]),
            "device": DEVICE, "band": BAND, "q": q,
            "step_values": v.tolist(),
            "near_line": near[tested].tolist(),
            "threshold": t_dev,
            "n_tested": int(tested.sum()), "n_kept": int(kept.sum()),
            "kept_near_line": int((kept & near).sum()),
            "test_thresholds": per_dev}


# ---- pages -----------------------------------------------------------------
def page(pdf, title, bullets, draw, fig_h=4.2):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.94, title, fontsize=16, fontweight="bold", color=INK)
    y = 0.90
    for b in bullets:
        fig.text(0.09, y, "•", fontsize=10.5, color=INK, va="top")
        fig.text(0.115, y, b, fontsize=10.5, color=INK, va="top")
        y -= 0.03
    draw(fig, y - 0.03, fig_h)
    pdf.savefig(fig)
    plt.close(fig)


def p_toy(fig, top, h):
    vals = np.array([0.05, 0.4, 0.1, 3.2, 0.2, 0.08, 0.6, 2.5, 0.3, 0.15])
    q = 0.6
    t = np.quantile(vals, q)
    ax = fig.add_axes([0.12, top - 0.42, 0.38, 0.38])
    ax.bar(range(1, 11), vals, color=[KEEP_C if x > t else DROP_C
                                      for x in vals])
    ax.axhline(t, ls="--", color=INK, lw=0.9)
    ax.set_title("10 tested pixels, in measured order", fontsize=9)
    ax.set_xlabel("pixel")
    ax.set_ylabel("step value")
    ax.set_xticks(range(1, 11))
    ax2 = fig.add_axes([0.58, top - 0.42, 0.38, 0.38])
    s = np.sort(vals)
    ax2.bar(range(1, 11), s, color=[KEEP_C if x > t else DROP_C for x in s])
    ax2.axhline(t, ls="--", color=INK, lw=0.9)
    ax2.axvline(6.5, color="#888", lw=0.6, ls=":")
    ax2.text(3.5, 2.9, "lowest 60 %\n(dropped)", ha="center", fontsize=8.5,
             color="#666")
    ax2.text(8.5, 2.9, "top 40 %\n(kept)", ha="center", fontsize=8.5,
             color=KEEP_C)
    ax2.set_title("the same values, sorted", fontsize=9)
    ax2.set_xlabel("rank")
    ax2.set_xticks(range(1, 11))
    fig.text(0.12, top - 0.48, "Made-up numbers, for the idea only.  "
             "Dashed line: the 0.6-quantile = %.2f  (np.quantile(v, 0.6))."
             % t, fontsize=8.5, color="#555")


def make_p_device(d):
    def draw(fig, top, h):
        v = np.array(d["step_values"])
        near = np.array(d["near_line"])
        t = d["threshold"]
        ax = fig.add_axes([0.12, top - 0.33, 0.82, 0.30])
        bins = np.logspace(np.log10(v[v > 0].min()), np.log10(v.max()),
                           50)
        ax.hist([v[~near], v[near]], bins=bins, stacked=True,
                color=[DROP_C, LINE_C],
                label=["pixel away from the true lines",
                       "pixel on / next to a true line"])
        ax.axvline(t, ls="--", color=INK, lw=1)
        ax.text(t * 1.08, ax.get_ylim()[1] * 0.92,
                "threshold of this device = %.3f\n(its %.1f-quantile)"
                % (t, d["q"]), fontsize=8.5, va="top")
        ax.set_xscale("log")
        ax.set_xlabel("step value of a tested pixel (log scale)")
        ax.set_ylabel("number of pixels")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.set_title("Fig. 7 device (%s), ±%d px strip: %d tested pixels, "
                     "%d kept (right of the line)"
                     % (d["device"], d["band"], d["n_tested"], d["n_kept"]),
                     fontsize=9)
        tt = np.array(d["test_thresholds"])
        ax2 = fig.add_axes([0.12, top - 0.68, 0.82, 0.27])
        o = np.argsort(tt)
        ax2.plot(range(1, len(tt) + 1), tt[o], "o", ms=3.5, color=KEEP_C)
        ax2.set_xlabel("test device (sorted by its threshold)")
        ax2.set_ylabel("threshold (step value)")
        ax2.set_title("Same q = %.1f on all %d test devices: the threshold "
                      "NUMBER differs, %.3f to %.3f"
                      % (d["q"], len(tt), tt.min(), tt.max()), fontsize=9)
    return draw


def make_p_choose(d):
    def draw(fig, top, h):
        ax = fig.add_axes([0.12, top - 0.52, 0.82, 0.48])
        cols = {"1": "#7fb3e6", "2": KEEP_C, "3": "#b45309"}
        for b, f in d["val_f1"].items():
            ax.plot(d["QS"], f, "o-", ms=3.5, lw=1, color=cols[b],
                    label="±%s px strip" % b)
            qb = d["q_by_band"][b]
            ax.plot(qb, max(f), "o", ms=10, mfc="none", mec=cols[b], mew=1.4)
        ax.set_xlabel("quantile level q")
        ax.set_ylabel("mean F1@1 on the %d validation devices" % d["n_val"])
        ax.legend(frameon=False)
        ax.set_title("Ringed: the q that was kept for each strip", fontsize=9)
    return draw


def p_text(fig, top, h):
    box = dict(boxstyle="round,pad=0.6", fc="#fdf2f2", ec="#d9a3a3")
    fig.text(0.10, top - 0.02, "Submitted text (Sec. 2.4.2)  -- what the "
             "referee read", fontsize=10, fontweight="bold")
    fig.text(0.10, top - 0.07, '"... one threshold, chosen on the validation '
             'devices, serves all devices."', fontsize=10, style="italic",
             bbox=box)
    box2 = dict(boxstyle="round,pad=0.6", fc="#eef6ee", ec="#9cc59c")
    fig.text(0.10, top - 0.15, "What the code does (and what the text must "
             "say)", fontsize=10, fontweight="bold")
    fig.text(0.10, top - 0.27,
             '"A swept pixel is retained when its step value, along either '
             'gate\ndirection, exceeds the q-quantile of the step values of '
             'all tested\npixels of that device. The quantile level q is '
             'chosen for each\nhalf-width on the validation devices '
             '(q = 0.6 at ±1 and ±2 px,\n0.7 at ±3 px), so the threshold '
             'itself is computed on each device\nfrom its own '
             'measurements."', fontsize=10, style="italic", bbox=box2)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(CACHE) and "--recompute" not in sys.argv:
        with open(CACHE, encoding="utf-8") as fh:
            d = json.load(fh)
    else:
        d = compute()
        with open(CACHE, "w", encoding="utf-8") as fh:
            json.dump(d, fh)
    q, keep = d["q"], 100 * d["n_kept"] / d["n_tested"]
    tt = np.array(d["test_thresholds"])
    with PdfPages(PDF) as pdf:
        page(pdf, "1. What a q-quantile is", [
            "Sort the numbers. The q-quantile is the value below which a "
            "fraction q of them lie.",
            "q = 0.6: 60 % of the step values lie below it, 40 % above.",
            "Step 2 keeps the pixels above it: the top 1 − q of the tested "
            "pixels.",
            "It is a rank, not a fixed number: \"keep the top 40 %\", "
            "not \"keep everything above 0.5\"."], p_toy)
        page(pdf, "2. On a real device", [
            "Each device gets its own threshold, computed from its own "
            "step values.",
            "Fig. 7 device: threshold %.3f; %d of %d tested pixels kept "
            "(%.0f %%, close to 1 − q = %.0f %%)."
            % (d["threshold"], d["n_kept"], d["n_tested"], keep,
               100 * (1 - q)),
            "Pixels on a line (red) have large step values; the rest pile "
            "up at small values.",
            "Same q, 50 test devices: the threshold number ranges from "
            "%.3f to %.3f." % (tt.min(), tt.max())],
            make_p_device(d))
        page(pdf, "3. How q was chosen", [
            "q is the only setting. It was tried at %d values, 0.3 to 0.98."
            % len(d["QS"]),
            "For each, Step 2 ran on the %d validation devices; the q with "
            "the best mean F1@1 was kept." % d["n_val"],
            "Result: q = %s (±1 px), %s (±2 px), %s (±3 px)  -- as in "
            "table.csv." % (d["q_by_band"]["1"], d["q_by_band"]["2"],
                            d["q_by_band"]["3"]),
            "The %d test devices were never used to choose q."
            % d["n_test"]], make_p_choose(d))
        page(pdf, "4. Why the referee raised it", [
            "The paper said one threshold NUMBER serves all devices. The "
            "code fixes q instead.",
            "The referee read the code (GitHub, commit e78f148) and saw "
            "the difference.",
            "They have no problem with the quantile; they want the text to "
            "match the code.",
            "So the rule must stay in the paper; it can be said in two "
            "sentences (below)."], p_text)
    print(PDF)
    print({k: d[k] for k in ("q_by_band", "threshold", "n_tested", "n_kept",
                             "kept_near_line")},
          "test thresholds %.3f-%.3f" % (tt.min(), tt.max()))


if __name__ == "__main__":
    main()
