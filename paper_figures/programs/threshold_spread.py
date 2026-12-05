"""Why the same q gives thresholds that differ by an order of magnitude.

    python paper_figures/programs/threshold_spread.py

For every test device at w = 2 px and its chosen q, the threshold T (the
q-quantile of the device's step values, as run_19 computes it) together
with what could set it: the fraction of tested pixels in the upper group
(r > 0.2), the fraction within 1 px of a true line, and the median / 90th
percentile of the background and line step values.  Written for the text
of the proposed Sec. 2.4.4 (user, 2026-12-05), which reads the numbers from
manuscript/jjap/3_methods/figures/threshold_spread.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_step_threshold_figure as M                   # noqa: E402

R = M.R
OUT = os.path.join(M.OUT, "threshold_spread.json")
HI = 0.2                       # the upper group of Fig. 8(d)


def main():
    from csdrecon.ml import grid_train
    from run_7_virtual_gates import model_dir
    from scipy.stats import spearmanr
    net, ck = grid_train.load(os.path.join(R.RUN_DIR, R.CELL, model_dir(
        R.RUN_DIR, R.CELL), "unet.pt"))
    test = R.load(net, float(ck["threshold"]), "test")
    q = M.table_q()[M.W]
    rows = []
    for k in range(len(test["Y"])):
        s_ = R.dilate(test["B"][k], M.W)
        m_ = s_ | (test["X"][k, 1] > 0.5)
        _, Rk, tk = R.sweep_lines(test["Z"][k], s_, q, m_)
        v, near = Rk[tk], R.dilate(test["Y"][k], 1)[tk]
        rows.append(dict(
            name=test["names"][k], T=float(np.quantile(v, q)),
            f_hi=float((v > HI).mean()), f_near=float(near.mean()),
            med_bg=float(np.median(v[~near])),
            p90_bg=float(np.quantile(v[~near], 0.9)),
            med_line=float(np.median(v[near]))))
    with open(M.CACHE, encoding="utf-8") as fh:
        tt = json.load(fh)["test_thresholds"]
    assert np.allclose(sorted(tt), sorted(r["T"] for r in rows))
    lo = [r for r in rows if r["f_hi"] <= 1 - q]
    hi = [r for r in rows if r["f_hi"] > 1 - q]
    # the split by the upper-group fraction is the split of the thresholds
    assert max(r["T"] for r in lo) < HI < min(r["T"] for r in hi)
    rng = lambda L, k: [min(r[k] for r in L), max(r[k] for r in L)]  # noqa
    out = dict(
        q=q, n=len(rows), n_lo=len(lo), n_hi=len(hi),
        T_lo=rng(lo, "T"), T_hi=rng(hi, "T"),
        med_line_lo=rng(lo, "med_line"), med_line_hi=rng(hi, "med_line"),
        rho_T_p90bg_lo=float(spearmanr([r["T"] for r in lo],
                                       [r["p90_bg"] for r in lo])[0]),
        rho_T_medline_lo=float(spearmanr([r["T"] for r in lo],
                                         [r["med_line"] for r in lo])[0]),
        devices=rows)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "devices"},
                     indent=1))


if __name__ == "__main__":
    main()
