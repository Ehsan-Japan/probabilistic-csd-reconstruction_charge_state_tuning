"""Fig. 8(f): the pixels the step threshold retains in the window of
Fig. 8(b), with the true lines (sample_451, w = 2 px, q of the study).

    python paper_figures/programs/fig8_kept.py

Uses run_19's own load / dilate / sweep_lines (as Fig. 7(k)) and writes
manuscript/jjap/3_methods/figures/fig8_kept.json; the window is the one of
step_value_explained.json (13 x 19 pixels around P), checked against its
true-line and measured maps.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_step_threshold_figure as M                   # noqa: E402

R = M.R
OUT = os.path.join(M.OUT, "fig8_kept.json")


def main():
    from csdrecon.ml import grid_train
    from run_7_virtual_gates import model_dir
    sv = M.step_value_data()
    net, ck = grid_train.load(os.path.join(R.RUN_DIR, R.CELL, model_dir(
        R.RUN_DIR, R.CELL), "unet.pt"))
    test = R.load(net, float(ck["threshold"]), "test")
    q = M.table_q()[M.W]
    i = test["names"].index(sv["device"])
    Y, B, Z, X = test["Y"][i], test["B"][i], test["Z"][i], test["X"][i]
    strip = R.dilate(B, M.W)
    measured = strip | (X[1] > 0.5)
    kept, Rmap, tested = R.sweep_lines(Z, strip, q, measured)
    pa, pb = sv["P"]
    win = (slice(pa - 6, pa + 7), slice(pb - 9, pb + 10))
    assert np.array_equal(Y[win].astype(int), np.array(sv["zoom_true"]))
    assert np.array_equal(measured[win], np.array(sv["zoom_measured"], bool))
    assert not (B[win] & ~strip[win]).any()
    near = R.dilate(Y, 1)
    out = dict(device=sv["device"], w=M.W, q=q,
               kept=kept[win].astype(int).tolist(),
               tested=tested[win].astype(int).tolist(),
               unet=B[win].astype(int).tolist(),      # Fig. 8(b), as 7(b)
               n_kept_win=int(kept[win].sum()),
               n_kept_near_win=int((kept & near)[win].sum()),
               n_true_win=int(Y[win].sum()),
               n_true_found_win=int((Y & R.dilate(kept, 1))[win].sum()),
               n_kept=int(kept.sum()), n_kept_near=int((kept & near).sum()))
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    print({k: v for k, v in out.items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()
