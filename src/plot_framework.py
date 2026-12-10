"""Framework figures in the style of the Transformer architecture figure (Vaswani et al., 2017):
pastel rounded boxes with thin dark borders, grey rounded containers for stages, plain sans-serif labels,
data flowing bottom -> top.

  figures/framework_current.{png,svg}  : pipeline of the best submission so far
  figures/framework_planned.{png,svg}  : planned pipeline (two-axis matching + learning-to-rank combiner)

usage: python src/plot_framework.py [--out_dir figures]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none"})

# colours picked to match the Transformer figure
PINK = "#F8CECC"     # inputs (embeddings in the original)
ORANGE = "#FBE0BC"   # neural encoders (multi-head attention)
BLUE = "#CFE6F7"     # score fusion (feed forward)
YELLOW = "#F4F1C0"   # lexical / rule-based steps (add & norm)
GREEN = "#D5EBD0"    # output (softmax)
LAVENDER = "#E3DDF0"  # learned combiner (linear)
GREY = "#F0F0F0"     # stage containers
EDGE = "#333333"


class Canvas:
    def __init__(self, w, h):
        self.fig, self.ax = plt.subplots(figsize=(w, h))
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")

    def box(self, x, y, w, h, text, color, size=10, bold=False, r=0.12, lw=0.9, z=2, style="-"):
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=color, ec=EDGE, lw=lw, zorder=z, ls=style))
        if text:
            self.ax.text(x, y, text, ha="center", va="center", fontsize=size, zorder=z + 1,
                         fontweight="bold" if bold else "normal", linespacing=1.25)
        return (x, y, w, h)

    def stage(self, x0, y0, x1, y1, label, side="left"):
        self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.3",
                                         fc=GREY, ec=EDGE, lw=1.0, zorder=0))
        if side == "left":
            self.ax.text(x0 - 0.15, (y0 + y1) / 2, label, ha="right", va="center", fontsize=10.5)
        else:
            self.ax.text(x1 + 0.15, (y0 + y1) / 2, label, ha="left", va="center", fontsize=10.5)

    def arrow(self, p, q, style="-", rad=0.0, lw=0.9, color=EDGE):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=4,head_width=2.2", lw=lw, color=color,
                                          ls=style, connectionstyle=f"arc3,rad={rad}", zorder=1,
                                          shrinkA=0, shrinkB=0))

    def line(self, pts, style="-", lw=0.9):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=EDGE, lw=lw, ls=style, zorder=1, solid_capstyle="butt")

    def note(self, x, y, text, size=8.5, ha="center", style="italic"):
        self.ax.text(x, y, text, ha=ha, va="center", fontsize=size, style=style, color="#222222")

    def circle(self, x, y, text, r=0.2):
        self.ax.add_patch(plt.Circle((x, y), r, fc="white", ec=EDGE, lw=0.9, zorder=2))
        self.ax.text(x, y, text, ha="center", va="center", fontsize=11, zorder=3)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        for ext in ["png", "svg"]:
            self.fig.savefig(path.with_suffix("." + ext), dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close(self.fig)


def top(b):
    return (b[0], b[1] + b[3] / 2)


def bottom(b):
    return (b[0], b[1] - b[3] / 2)


def current(out):
    c = Canvas(12.2, 13.6)
    # inputs
    rev = c.box(3.2, 0.7, 2.6, 0.8, "5 Reviews\n(query)", PINK)
    cat = c.box(7.0, 0.7, 3.4, 0.8, "Item Catalog (50k)\ntitle, store, features, description", PINK, size=9.5)
    trv = c.box(10.2, 0.7, 2.2, 0.8, "Train Reviews\n(20k items)", PINK, size=9.5)

    # stage 1: retrieval
    c.stage(1.2, 1.7, 8.9, 6.55, "Candidate\nRetrieval")
    bm = c.box(2.6, 2.75, 2.2, 0.75, "BM25\n(k1=3, b=1)", YELLOW)
    qe = c.box(5.0, 2.75, 2.1, 0.85, "Query Encoder\n+ mean pooling", ORANGE, size=9.5)
    ie = c.box(7.5, 2.75, 2.1, 0.85, "Item Encoder\n+ mean pooling", ORANGE, size=9.5)
    c.note(6.25, 3.42, "BERT, shared weights", size=8)
    cos = (6.25, 4.15)
    c.circle(*cos, "·")
    c.note(6.75, 4.15, "cosine", size=8.5, ha="left")
    hy = c.box(4.4, 5.25, 4.6, 0.75, "Hybrid Fusion\n0.3·z(BM25) + 0.7·z(dense)", BLUE)
    c.note(7.75, 5.25, "top-100\ncandidates", size=8.5)

    c.line([top(rev), (3.2, 1.95), (2.6, 1.95), bottom(bm)])
    c.arrow((2.6, 1.96), bottom(bm))
    c.line([(3.2, 1.95), (5.0, 1.95)])
    c.arrow((5.0, 1.94), bottom(qe))
    c.line([top(cat), (7.0, 1.95), (7.5, 1.95)])
    c.arrow((7.5, 1.94), bottom(ie))
    c.line([(7.0, 1.82), (2.0, 1.82)])  # BM25 also indexes the catalog
    c.arrow((2.0, 1.82), (2.0, 2.37))
    c.arrow(top(qe), (cos[0] - 0.16, cos[1] - 0.12), rad=-0.2)
    c.arrow(top(ie), (cos[0] + 0.16, cos[1] - 0.12), rad=0.2)
    c.arrow(top(bm), (2.6, 4.87))
    c.arrow((cos[0], cos[1] + 0.2), (cos[0], 4.87))

    # stage 2: reranking
    c.stage(1.2, 7.0, 8.9, 10.15, "Re-ranking")
    ce = c.box(4.4, 7.95, 4.6, 0.85, "Cross-Encoder (BERT)\n[CLS] reviews [SEP] item", ORANGE)
    c.note(6.85, 7.25, "listwise loss over 1 gold + 7 hard negatives", size=8)
    sf = c.box(4.4, 9.35, 4.6, 0.75, "Score Fusion\nz(ce) + 2·z(hybrid)", BLUE)
    c.arrow(top(hy), bottom(ce))
    c.line([(hy[0] - hy[2] / 2, 5.25), (1.6, 5.25), (1.6, 9.35)])
    c.arrow((1.6, 9.35), (sf[0] - sf[2] / 2, 9.35))
    c.arrow(top(ce), bottom(sf))

    # self-training loop (right)
    pl = c.box(10.2, 9.35, 2.2, 1.0, "Pseudo-labels\nagree, unique,\nmargin ≥ 4.75", YELLOW, size=9)
    c.arrow((sf[0] + sf[2] / 2, 9.35), (pl[0] - pl[2] / 2, 9.35))
    c.line([bottom(pl), (10.2, 7.95)], style="--")
    c.arrow((10.2, 7.95), (ce[0] + ce[2] / 2, 7.95), style="--")
    c.note(8.3, 8.17, "retrain CE on train + pseudo", size=8)
    c.note(10.2, 10.1, "Self-training", size=9.5, style="normal")

    # stage 3: review memory
    rm = c.box(4.4, 11.05, 4.6, 0.8, "+ 1.0·z(BM25 on item text\n+ its train reviews)", BLUE)
    c.arrow(top(sf), bottom(rm))
    c.line([top(trv), (10.2, 1.95)])
    c.line([(10.2, 1.95), (11.85, 1.95), (11.85, 11.05)])
    c.arrow((11.85, 11.05), (rm[0] + rm[2] / 2, 11.05))
    c.note(9.0, 11.3, "review memory", size=8.5)

    out_b = c.box(4.4, 12.55, 3.0, 0.75, "Top-10 Item IDs", GREEN)
    c.arrow(top(rm), bottom(out_b))
    c.note(4.4, 13.25, "val R@10 0.700 (before memory)  ·  Kaggle public R@10 0.7327", size=8.5, style="normal")
    c.save(out / "framework_current")


def planned(out):
    c = Canvas(13.4, 12.2)
    rev = c.box(3.0, 0.7, 2.6, 0.8, "5 Reviews\n(query)", PINK)
    cat = c.box(6.9, 0.7, 3.2, 0.8, "Item Metadata\ntitle, store, features, desc.", PINK, size=9.5)
    mem = c.box(10.6, 0.7, 3.0, 0.8, "Item Reviews\ntrain (real) or GPT (synthetic)", PINK, size=9)

    c.stage(1.0, 1.7, 12.3, 6.0, "Two-axis\nRetrieval")
    enc = c.box(3.0, 2.8, 2.6, 0.95, "Review Encoder\nper review → attention\npooling", ORANGE, size=9)
    me = c.box(6.9, 2.8, 2.4, 0.8, "Item Encoder\n(metadata)", ORANGE, size=9.5)
    re_ = c.box(10.6, 2.8, 2.4, 0.8, "Item Encoder\n(reviews)", ORANGE, size=9.5)
    c.note(8.75, 2.15, "one shared BERT, input-type prefix", size=8)
    a1 = c.box(5.6, 4.4, 2.4, 0.75, "Axis 1\nreviews ↔ metadata", YELLOW, size=9.5)
    a2 = c.box(9.4, 4.4, 2.4, 0.75, "Axis 2\nreviews ↔ item reviews", YELLOW, size=9.5)
    bm = c.box(2.2, 4.4, 1.9, 0.75, "BM25\n(both axes)", YELLOW, size=9.5)
    c.arrow(top(rev), bottom(enc))
    c.arrow(top(cat), bottom(me))
    c.arrow(top(mem), bottom(re_))
    # query vector goes to both axes along one horizontal line
    c.line([top(enc), (3.0, 3.75), (8.8, 3.75)])
    c.arrow((5.0, 3.75), (5.0, 4.02))
    c.arrow((8.8, 3.75), (8.8, 4.02))
    c.line([top(me), (6.9, 3.6), (6.2, 3.6)])
    c.arrow((6.2, 3.6), (6.2, 4.02))
    c.line([top(re_), (10.6, 3.6), (10.0, 3.6)])
    c.arrow((10.0, 3.6), (10.0, 4.02))
    c.arrow((2.2, 1.1), bottom(bm))
    cu = c.box(6.4, 5.5, 10.2, 0.55, "Candidates: union of top-100 per scorer", BLUE, size=9.5)
    for b in (bm, a1, a2):
        c.arrow(top(b), (b[0], 5.22))

    c.stage(1.0, 6.45, 12.3, 8.25, "Re-ranking")
    c1 = c.box(4.6, 7.35, 4.4, 0.85, "Cross-Encoder A\n[CLS] reviews [SEP] metadata", ORANGE, size=9.5)
    c2 = c.box(9.4, 7.35, 4.4, 0.85, "Cross-Encoder B\n[CLS] reviews [SEP] item reviews", ORANGE, size=9.5)
    c.arrow((4.6, 5.78), bottom(c1))
    c.arrow((9.4, 5.78), bottom(c2))

    ltr = c.box(6.6, 9.35, 7.2, 1.15, "Learning-to-Rank Combiner (gradient-boosted trees)\nfeatures: all scores + ranks, has real / synthetic reviews,\nquery-level margins", LAVENDER, size=9.5)
    c.arrow(top(c1), (4.6, 8.78))
    c.arrow(top(c2), (9.4, 8.78))
    c.line([(cu[0] + cu[2] / 2, 5.5), (12.6, 5.5), (12.6, 9.35)], style=":")
    c.arrow((12.6, 9.35), (ltr[0] + ltr[2] / 2, 9.35), style=":")
    c.note(12.7, 7.35, "retrieval\nscores", size=8, ha="left")
    c.note(1.1, 9.35, "trained on held-out\nqueries with a\nsplit-review simulation", size=8, ha="left")
    o = c.box(6.6, 11.0, 3.0, 0.75, "Top-10 Item IDs", GREEN)
    c.arrow(top(ltr), bottom(o))
    c.note(6.6, 11.75, "planned pipeline", size=9, style="italic")
    c.save(out / "framework_planned")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="figures")
    out = Path(p.parse_args().out_dir)
    current(out)
    planned(out)
