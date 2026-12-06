"""Merged figure of the constant-capacitance model and the transition lines
(user, 2026-12-06): "merge figure 3a with figure 4 ... we dont need matrice
(figure 3b) ... it will become 1*4".

  (a)      the capacitor network, cropped from dqd_model_full_bigb_v3.png
           (its matrices panel (b) is dropped, and so is its "(a)" label)
  (b)-(d)  the transition-line panels of pixel_quantisation, exported with
           the letters b, c, d (PQ_LETTERS=bcd make_pixel_quantisation_ai.py)

The boxed "a" is the boxed label of the original pixel_quantisation.png, so
all four labels have the same style.  Output:
manuscript/jjap/3_methods/figures/fig_model_and_lines.png
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "manuscript" / "jjap" / "3_methods" / "figures"
CIRCUIT = FIGS / "dqd_model_full_bigb_v3.png"
LINES_ABC = FIGS / "pixel_quantisation.png"          # source of the boxed "a"
LINES_BCD = (ROOT / "paper_figures" / "deck_figures" / "pixel_quantisation"
             / "pixel_quantisation_bcd.png")
OUT = FIGS / "fig_model_and_lines.png"


def ink(im, thr=200):
    return np.asarray(im.convert("L")) < thr


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def main():
    lines = Image.open(LINES_BCD).convert("RGB")
    abc = Image.open(LINES_ABC).convert("RGB")
    assert lines.size == abc.size
    W, H = lines.size

    # (a): the circuit only.  The matrices start right of the widest blank
    # column band; the "(a)" label is the ink in the top-left corner.
    circ = Image.open(CIRCUIT).convert("RGB")
    m = ink(circ)
    cols = m.any(axis=0)
    cw = circ.size[0]
    gaps, run = [], 0
    for x in range(cw):
        run = run + 1 if not cols[x] else 0
        gaps.append(run)
    gap_end = int(np.argmax(gaps[: int(cw * 0.75)]))  # widest gap, left 3/4
    cut = gap_end - gaps[gap_end] + 1                  # start of that gap
    assert 0.45 * cw < cut < 0.7 * cw, cut
    m[:, cut:] = False
    lab = m[: int(0.09 * m.shape[0]), : int(0.06 * cw)]   # "(a)" label
    assert lab.any()
    m[: int(0.09 * m.shape[0]), : int(0.06 * cw)] = False
    x0, y0, x1, y1 = bbox(m)
    circ = circ.crop((x0, y0, x1, y1))

    # the square plot of panel (b) sets the height of the circuit
    pm = ink(lines, 120)
    rows = np.nonzero(pm[:, : W // 3].sum(axis=1) > 0.5 * (W // 3) * 0.6)[0]
    # plot frame of the first panel: long horizontal frame lines
    frame = [y for y in range(H) if pm[y, : W // 3].sum() > 0.6 * (W // 3)]
    assert frame, "no frame line found"
    top, bot = min(frame), max(frame)
    h = int(round((bot - top) * 1.30))
    w = int(round(circ.size[0] * h / circ.size[1]))
    circ = circ.resize((w, h), Image.LANCZOS)

    # boxed "a": the box just inside the top-left corner of the first
    # panel's frame (left frame edge = a long vertical line)
    am = ink(abc, 120)
    fx = next(x for x in range(W // 3)
              if am[top:bot, x].sum() > 0.6 * (bot - top))
    box = abc.crop((fx + 6, top + 6, fx + 80, top + 80))
    bx0, by0, bx1, by1 = bbox(ink(box, 120))
    box = box.crop((bx0, by0, bx1, by1))
    assert 30 < box.size[0] < 70 and abs(box.size[0] - box.size[1]) < 4,         box.size

    pad = int(0.02 * W)
    canvas = Image.new("RGB", (w + pad + W + box.size[0] // 2, H), "white")
    y_c = top
    canvas.paste(circ, (pad // 2 + box.size[0] // 2, y_c))
    canvas.paste(lines, (w + pad + box.size[0] // 2, 0))
    canvas.paste(box, (pad // 2, top))
    canvas.save(OUT, dpi=(600, 600))
    print("wrote", OUT, canvas.size, "circuit", (w, h), "cut at", cut)


if __name__ == "__main__":
    main()
