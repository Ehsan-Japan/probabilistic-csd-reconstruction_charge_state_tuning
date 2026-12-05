"""Fig. 8, section 1 ("Which pixels are tested"), drawn in Adobe Illustrator.

    python paper_figures/programs/make_step_tested_pixels_ai.py [--cached]

Writes an ExtendScript (.jsx) and runs it in Illustrator over COM (as
make_pixel_labelling_ai.py does).  Nothing is drawn by hand: every cell,
dot, frame and count comes from the device data of Fig. 7 (sample_451,
w = 2 px), via manuscript/explainers/step_value_explained.json and, for the
number of ray pixels outside the strip, run_19's own load/dilate (cached in
step_tested_pixels.json).

Output (manuscript/jjap/3_methods/figures/):
    step_tested_pixels.ai   editable, one named layer per element group
    step_tested_pixels.pdf  vector; placed on top of Fig. 8 by
                            make_step_threshold_figure.py
    step_tested_pixels.svg  vector, text outlined

Layers (top to bottom in Illustrator):
    a labels, a marks, a stencils, a centre pixels, a grids, a legend,
    b labels, b P frames, b true line, b grid lines, b cells,
    b legend, b legend counts, rule note, header
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from make_pixel_labelling_ai import JSX_HELPERS, rgb      # noqa: E402

OUT = os.path.join(ROOT, "manuscript", "jjap", "3_methods", "figures")
NAME = "step_tested_pixels"
SV = os.path.join(ROOT, "manuscript", "explainers", "step_value_explained.json")
COUNTS = os.path.join(OUT, NAME + ".json")

# same palette as make_step_threshold_figure.py (Okabe-Ito based)
V1C, V2C, LINEC = "#009E73", "#E69F00", "#D55E00"
MAP_BOTH, MAP_ONE, MAP_NONE, MAP_RAY = "#cfe2f3", "#f8dfa6", "#6b7280", \
    "#e5e7eb"
MEAS_C, CROSS_C, CHECK_C = "#dfe7f0", "#c0392b", "#009E73"
INK, SLATE, LIGHT_SLATE, GRID = "#111827", "#4b5563", "#9ca3af", "#c9d0d9"

WPT = 15.49 / 2.54 * 72          # artboard width = Fig. 8 width, pt
HPT = 338.0
SHOW_COUNTS = True               # counts sit on their own layer


def ray_count():
    """Ray pixels of Step 1 outside the strip, on the whole device."""
    if "--cached" in sys.argv and os.path.exists(COUNTS):
        with open(COUNTS) as fh:
            return json.load(fh)
    sys.path.insert(0, os.path.join(ROOT, "docs", "charge_states"))
    import make_step_value_explained as S
    from csdrecon.ml import grid_train
    R = S.R
    net, ck = grid_train.load(os.path.join(
        R.RUN_DIR, R.CELL, S.model_dir(R.RUN_DIR, R.CELL), "unet.pt"))
    t = R.load(net, float(ck["threshold"]), "test")
    i = t["names"].index(S.DEVICE)
    st = R.dilate(t["B"][i], S.W)
    meas = st | (t["X"][i][1] > 0.5)
    c = dict(n_strip=int(st.sum()), n_ray=int((meas & ~st).sum()))
    with open(COUNTS, "w") as fh:
        json.dump(c, fh)
    return c


def build_jsx(sv, cnt):
    m = np.array(sv["zoom_measured"], bool)
    st = np.array(sv["zoom_strip"], bool)
    u1 = np.array(sv["zoom_v1"], bool)
    u2 = np.array(sv["zoom_v2"], bool)
    tr = np.array(sv["zoom_true"], bool)
    nr, nc = m.shape
    py, px = 6, 9                            # P in the zoom
    assert st[py, px] and u1[py, px] and u2[py, px]
    # the counts on the legend, checked against the zoom's own classes
    assert cnt["n_strip"] == sv["n_strip"]
    assert sv["n_both"] + sv["n_one"] + sv["n_none"] == sv["n_strip"]

    def pick(cls):
        want = {"both": st & u1 & u2, "v1": st & u1 & ~u2,
                "none": st & ~u1 & ~u2}[cls]
        c = [(abs(y - py) + abs(x - px), y, x)
             for y, x in zip(*np.nonzero(want))
             if 2 <= y < nr - 2 and 2 <= x < nc - 2]
        return min(c)[1:]

    js = []
    a = js.append
    a("var doc = app.documents.add(DocumentColorSpace.RGB, %.3f, %g);"
      % (WPT, HPT))
    a(JSX_HELPERS)
    a(r"""
var base0 = doc.layers[0];
function L(name){ var l = doc.layers.add(); l.name = name; doc.activeLayer = l; return l; }
// a vector check mark / cross, centred on (x, y)
function chk(x, y, s, c){
  var p = line([[x - 0.42*s, y + 0.02*s], [x - 0.12*s, y + 0.34*s], [x + 0.44*s, y - 0.36*s]], c, 1.3);
  p.strokeCap = StrokeCap.ROUNDENDCAP; p.strokeJoin = StrokeJoin.ROUNDENDJOIN; return p;
}
function crs(x, y, s, c){
  var p = line([[x - 0.36*s, y - 0.36*s], [x + 0.36*s, y + 0.36*s]], c, 1.3);
  var q = line([[x - 0.36*s, y + 0.36*s], [x + 0.36*s, y - 0.36*s]], c, 1.3);
  p.strokeCap = StrokeCap.ROUNDENDCAP; q.strokeCap = StrokeCap.ROUNDENDCAP;
}
// a run of text pieces and marks on one line; y: top of the text
// items: ["t", segs] | ["chk"] | ["x"] | ["gap", pt]; returns the end x
function seq(x, y, items, size, c){
  for (var k = 0; k < items.length; k++) {
    var it = items[k];
    if (it[0] == "t") { var t = text(x, y, it[1], size, c, "l"); x += t.width; }
    else if (it[0] == "gap") x += it[1];
    else { var s = size*0.78, cy = y + size*0.62;
           if (it[0] == "chk") chk(x + s*0.55, cy, s, %(chk)s); else crs(x + s*0.5, cy, s, %(crs)s);
           x += s*1.15; }
  }
  return x;
}
""" % dict(chk=rgb(CHECK_C), crs=rgb(CROSS_C)))

    V = lambda n: '["V",I],["%d",R,1]' % n          # noqa: E731

    # ---- header and rule note ---------------------------------------------
    a('L("header");')
    a('text(4.3, 4, [["1  Which pixels are tested",B]], 9, %s, "l");'
      % rgb(SLATE))
    a("line([[4.3,19],[%.3f,19]], %s, 0.6);" % (WPT - 4.3, rgb(LIGHT_SLATE)))
    a('L("rule note");')
    a('seq(44, 26, [["t",[["A direction is used only if both neighbors of ",R],'
      '["k",I],[" along it were measured (",R]]],["x"],'
      '["t",[[": not measured).",R]]]], 7.5, %s);' % rgb(SLATE))

    # ---- (a): three pixels in their 5 x 5 neighbourhood --------------------
    c = 14.0                                  # pt per cell
    gx0, gy = (44.0, 164.0, 284.0), 58.0
    cases = (("both", MAP_BOTH, "both directions usable", "P", "#111827"),
             ("v1", MAP_ONE, "one direction usable", "k", "#111827"),
             ("none", MAP_NONE, "not tested", "k", "#ffffff"))
    layer_js = {k: [] for k in ("grids", "centre", "stencils", "marks",
                                "labels")}
    status = []
    for (cls, fill, title, lab, lab_c), gx in zip(cases, gx0):
        cy, cx = pick(cls)
        if cls == "both":
            assert (cy, cx) == (py, px)
        w5 = m[cy - 2:cy + 3, cx - 2:cx + 3]
        G = layer_js["grids"].append
        for r in range(5):                    # r = 0 is the top row
            for q in range(5):
                G("rect(%g,%g,%g,%g,%s,%s,0.4);"
                  % (gx + q * c, gy + r * c, c, c,
                     rgb(MEAS_C) if w5[4 - r, q] else rgb("#ffffff"),
                     rgb(GRID)))
        G("rect(%g,%g,%g,%g,null,%s,0.6);"
          % (gx, gy, 5 * c, 5 * c, rgb(LIGHT_SLATE)))
        layer_js["centre"].append(
            "rect(%g,%g,%g,%g,%s,%s,1.0);"
            % (gx + 2 * c, gy + 2 * c, c, c, rgb(fill), rgb(INK)))
        layer_js["centre"].append(
            'text(%g,%g,[["%s",B]],8,%s,"c");'
            % (gx + 2.5 * c, gy + 2 * c + 2.6, lab, rgb(lab_c)))
        ok = (u1[cy, cx], u2[cy, cx])
        ins = 0.10 * c
        S = layer_js["stencils"].append
        # V1: the row through the pixel; V2: the column
        for (x, y, w, h), col, good in (
                ((gx + c, gy + 2 * c + ins, 3 * c, c - 2 * ins), V1C, ok[0]),
                ((gx + 2 * c + ins, gy + c, c - 2 * ins, 3 * c), V2C, ok[1])):
            S("var r_ = rect(%g,%g,%g,%g,null,%s,1.5);%s"
              % (x, y, w, h, rgb(col),
                 "" if good else " r_.strokeDashes = [3, 2];"))
        Mk = layer_js["marks"].append
        for (dy, dx) in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            if not m[cy + dy, cx + dx]:
                # dy = +1 is the row above (rows run upwards in the data)
                Mk("crs(%g,%g,%g,%s);" % (gx + (2 + dx + 0.5) * c,
                                          gy + (2 - dy + 0.5) * c, 0.62 * c,
                                          rgb(CROSS_C)))
        Lb = layer_js["labels"].append
        Lb('text(%g,%g,[["%s",B]],8,%s,"c");'
           % (gx + 2.5 * c, gy - 13, title, rgb(INK)))
        st_items = '[["t",[%s]],["gap",2],["%s"],["gap",9],["t",[%s]],["gap",2],["%s"]]' % (
            V(1), "chk" if ok[0] else "x", V(2), "chk" if ok[1] else "x")
        status.append((st_items, gy + 5 * c + 5, gx + 2.5 * c))
    a('L("a grids");')
    js.extend(layer_js["grids"])
    a('L("a centre pixels");')
    js.extend(layer_js["centre"])
    a('L("a stencils");')
    js.extend(layer_js["stencils"])
    a('L("a marks");')
    js.extend(layer_js["marks"])
    a('L("a labels");')
    a('text(6, %g, [["(a)",B]], 9, %s, "l");' % (gy - 14, rgb(INK)))
    # each status line is drawn at x = 0, grouped, then centred under its grid
    for items, y, xc in status:
        a("var Ly = doc.activeLayer, n0 = Ly.pageItems.length;"
          " var e_ = seq(0, %g, %s, 8, %s);"
          " var its = []; for (var k = 0; k < Ly.pageItems.length - n0; k++) its.push(Ly.pageItems[k]);"
          " var g_ = Ly.groupItems.add();"
          " for (var k = 0; k < its.length; k++) its[k].move(g_, ElementPlacement.PLACEATEND);"
          " g_.translate(%g - e_ / 2, 0);" % (y, items, rgb(INK), xc))
    for t in layer_js["labels"]:
        a(t)
    a('L("a legend");')
    for k, (fill, lab) in enumerate(((MEAS_C, "measured"),
                                     ("#ffffff", "not measured"))):
        y = gy + 1.2 * c + k * 18
        a("rect(%g,%g,9,9,%s,%s,0.5);" % (368, y, rgb(fill), rgb(LIGHT_SLATE)))
        a('text(%g,%g,[["%s",R]],8,%s,"l");' % (382, y - 0.5, lab, rgb(INK)))

    # ---- (b): the strip around P -------------------------------------------
    cb = 11.0
    bx, by = 44.0, 176.0
    img = {}
    for r in range(nr):
        for q in range(nc):
            if st[r, q] and u1[r, q] and u2[r, q]:
                f = MAP_BOTH
            elif st[r, q] and (u1[r, q] or u2[r, q]):
                f = MAP_ONE
            elif st[r, q]:
                f = MAP_NONE
            elif m[r, q]:
                f = MAP_RAY
            else:
                continue
            img[r, q] = f
    a('L("b cells");')
    for (r, q), f in img.items():
        a("rect(%g,%g,%g,%g,%s,null,0);"
          % (bx + q * cb, by + (nr - 1 - r) * cb, cb, cb, rgb(f)))
    a('L("b grid lines");')
    for q in range(1, nc):
        a("line([[%g,%g],[%g,%g]],%s,0.3);"
          % (bx + q * cb, by, bx + q * cb, by + nr * cb, rgb(GRID)))
    for r in range(1, nr):
        a("line([[%g,%g],[%g,%g]],%s,0.3);"
          % (bx, by + r * cb, bx + nc * cb, by + r * cb, rgb(GRID)))
    a("rect(%g,%g,%g,%g,null,%s,0.6);"
      % (bx, by, nc * cb, nr * cb, rgb(LIGHT_SLATE)))
    a('L("b true line");')
    for r, q in zip(*np.nonzero(tr)):
        a("dot(%g,%g,%g,%s);" % (bx + (q + 0.5) * cb,
                                 by + (nr - 1 - r + 0.5) * cb, 0.25 * cb,
                                 rgb(LINEC)))
    a('L("b P frames");')
    c0 = px - sv["cols"].index(sv["P"][1])
    nsw = len(sv["cols"])
    ypp = by + (nr - 1 - py) * cb
    a("rect(%g,%g,%g,%g,null,%s,1.6);"
      % (bx + c0 * cb, ypp, nsw * cb, cb, rgb(V1C)))
    a("rect(%g,%g,%g,%g,null,%s,1.6);"
      % (bx + px * cb, ypp - cb, cb, 3 * cb, rgb(V2C)))
    a("rect(%g,%g,%g,%g,%s,%s,0.5);"
      % (bx + px * cb, ypp, cb, cb, rgb(INK), rgb(INK)))
    a('text(%g,%g,[["P",B]],7,[255,255,255],"c");'
      % (bx + (px + 0.5) * cb, ypp + 1.6))
    a('L("b labels");')
    a('text(6, %g, [["(b)",B]], 9, %s, "l");' % (by - 14, rgb(INK)))
    a('var t_ = text(%g, %g, [%s,[" \\u2192",R]], 8, %s, "c");'
      % (bx + nc * cb / 2, by + nr * cb + 3, V(1), rgb(INK)))
    a('var t_ = text(0, 0, [%s,[" \\u2192",R]], 8, %s, "l"); t_.rotate(90);'
      ' t_.left = X(%g); t_.top = Y(%g) + t_.height / 2;'
      % (V(2), rgb(INK), bx - 15, by + nr * cb / 2))

    # legend of (b)
    xk, yk, dy = bx + nc * cb + 22, by + 10, 16.5
    items = (("sq", MAP_BOTH, "both directions usable", sv["n_both"]),
             ("sq", MAP_ONE, "one direction usable", sv["n_one"]),
             ("sq", MAP_NONE, "not tested", sv["n_none"]),
             ("sq", MAP_RAY, "ray pixel of Step 1", cnt["n_ray"]),
             ("dot", LINEC, "true transition line", None),
             ("fr", V1C, "P with neighbors along V1", None),
             ("fr", V2C, "P with neighbors along V2", None))
    a('L("b legend");')
    ends = []
    for k, (kind, colr, lab, n) in enumerate(items):
        y = yk + k * dy
        if kind == "sq":
            a("rect(%g,%g,9,9,%s,%s,0.5);" % (xk, y, rgb(colr),
                                              rgb(LIGHT_SLATE)))
        elif kind == "dot":
            a("dot(%g,%g,2.9,%s);" % (xk + 4.5, y + 4.5, rgb(colr)))
        else:
            a("rect(%g,%g,9,9,null,%s,1.4);" % (xk, y, rgb(colr)))
        if lab.endswith(("V1", "V2")):
            segs = '["%s",R],%s' % (lab[:-2], V(int(lab[-1])))
        else:
            segs = '["%s",R]' % lab
        a("var t_ = text(%g,%g,[%s],8,%s,\"l\"); var e%d = t_.left + t_.width;"
          % (xk + 15, y - 0.5, segs, rgb(INK), k))
        ends.append((k, n, y))
    if SHOW_COUNTS:
        a('L("b legend counts");')
        for k, n, y in ends:
            if n is not None:
                a('var t_ = text(0,%g,[["(%d)",R]],8,%s,"l"); t_.left = e%d + 3;'
                  % (y - 0.5, n, rgb(SLATE), k))
        a('text(%g,%g,[["strip pixels of the device: %d + %d + %d = %d",R]],7,%s,"l");'
          % (xk, yk + len(items) * dy + 4, sv["n_both"], sv["n_one"],
             sv["n_none"], sv["n_strip"], rgb(SLATE)))

    # ---- save and export ---------------------------------------------------
    out = OUT.replace("\\", "/")
    a(r"""
if (base0.pageItems.length == 0) base0.remove();
var base = "%(out)s/%(name)s";
var o = new IllustratorSaveOptions(); o.pdfCompatible = true;
doc.saveAs(new File(base + ".ai"), o);
var pdf = new PDFSaveOptions(); pdf.preserveEditability = false;
doc.saveAs(new File(base + ".pdf"), pdf);
var svg = new ExportOptionsSVG(); svg.embedRasterImages = true;
svg.fontType = SVGFontType.OUTLINEFONT;
doc.exportFile(new File(base + ".svg"), ExportType.SVG, svg);
doc.close(SaveOptions.DONOTSAVECHANGES);
"done";
""" % dict(out=out, name=NAME))
    # a failure closes this script's own document and reports the line
    js[0] = js[0].replace("var doc = ", "doc = ")
    return ("var doc;\ntry {\n" + "\n".join(js) +
            "\n} catch (err) { if (doc) doc.close(SaveOptions.DONOTSAVECHANGES);"
            " 'ERROR ' + err.line + ': ' + err; }")


def main():
    with open(SV) as fh:
        sv = json.load(fh)
    cnt = ray_count()
    jsx = os.path.join(OUT, NAME + ".jsx")
    with open(jsx, "w", encoding="utf-8") as fh:
        fh.write(build_jsx(sv, cnt))
    ps = ("$a = New-Object -ComObject Illustrator.Application; "
          "$a.UserInteractionLevel = -1; "
          "$a.DoJavaScriptFile('%s')" % jsx)
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       check=True, capture_output=True, text=True)
    assert "ERROR" not in r.stdout, r.stdout
    for ext in ("ai", "pdf", "svg"):
        f = os.path.join(OUT, "%s.%s" % (NAME, ext))
        print("%-4s %s" % (ext, "ok" if os.path.exists(f) else "MISSING"), f)


if __name__ == "__main__":
    main()
