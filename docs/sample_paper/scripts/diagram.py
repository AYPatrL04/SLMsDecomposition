"""Paper-style schematic diagrams (pipelines, architectures, study designs) in matplotlib.

Coordinates are inches on a canvas of the final printed size, so font sizes in points are the
sizes that will print. See references/diagrams.md for the conventions.

    import sys; sys.path.insert(0, "<skill>/scripts")
    from diagram import Diagram
    d = Diagram(7.2, 3.4, kinds={"model": ("#3081AF", None), "code": ("#7A7A7A", "#F3F3F1")})
    enc = d.box(0.2, 1.2, 1.1, 0.6, "model", title="Encoder", subtitle="frozen")
    rtr = d.box(1.7, 1.2, 1.1, 0.6, "code", title="Router")
    d.connect(enc, rtr)
    d.save("fig1_method")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

if "inline" not in mpl.get_backend().lower():
    mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

import figstyle  # noqa: E402

INK = "#222222"
MUTE = "#6B6B6B"
LINE = "#4A4A4A"

DEFAULT_KINDS = {  # edge, fill (None = auto tint). Colours from journal figures in the catalogue.
    "model": ("#3081AF", None),     # Yin 2019 Nature blue
    "code": ("#7A7A7A", "#F3F3F1"),
    "check": ("#E5761C", None),     # Yin 2019 Nature orange, darkened
    "train": ("#359C7D", None),     # Xu 2017 J R Soc Interface teal
    "frozen": ("#9A9A9A", "#E9E9E6"),
    "data": ("#7A7A7A", "#FFFFFF"),
}


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def left(self):
        return (self.x, self.y + self.h / 2)

    @property
    def right(self):
        return (self.x + self.w, self.y + self.h / 2)

    @property
    def top(self):
        return (self.x + self.w / 2, self.y + self.h)

    @property
    def bottom(self):
        return (self.x + self.w / 2, self.y)

    @property
    def center(self):
        return (self.x + self.w / 2, self.y + self.h / 2)


class Diagram:
    def __init__(self, width_in, height_in, kinds=None, venue="nature", family=None):
        figstyle.setup(venue, width=width_in / figstyle.MM, height_mm=height_in / figstyle.MM,
                       family=family)
        self.mono_family = figstyle.mono_font()
        self.kinds = {}
        for name, (edge, fill) in {**DEFAULT_KINDS, **(kinds or {})}.items():
            self.kinds[name] = (edge, fill or figstyle.tint(edge, 0.86))
        self.fig = plt.figure(figsize=(width_in, height_in))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width_in)
        self.ax.set_ylim(0, height_in)
        self.ax.axis("off")
        self.W, self.H = width_in, height_in

    # -- primitives -------------------------------------------------------------------------
    def box(self, x, y, w, h, kind="code", title=None, subtitle=None, body=None, lw=0.7,
            r=0.035, ls="-", ec=None, fc=None, z=2, title_size=6.5, body_size=5.5, mono_body=False):
        edge, fill = self.kinds[kind]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=fc or fill, ec=ec or edge, lw=lw, ls=ls, zorder=z))
        cy = y + h / 2
        if title and subtitle and not body:
            self.text(x + w / 2, cy + 0.055, title, size=title_size, weight="bold")
            self.text(x + w / 2, cy - 0.075, subtitle, size=body_size - 0.3, color=MUTE)
        elif title and (subtitle or body):
            ty = y + h - 0.11
            self.text(x + w / 2, ty, title, size=title_size, weight="bold")
            if subtitle:
                ty -= 0.12
                self.text(x + w / 2, ty, subtitle, size=body_size - 0.3, color=MUTE)
            if body:
                self.text(x + w / 2, (y + ty - 0.06) / 2, body, size=body_size, mono=mono_body)
        elif title:
            self.text(x + w / 2, cy, title, size=title_size, weight="bold")
        return Box(x, y, w, h)

    def container(self, x, y, w, h, title=None, ec="#B5B5B5"):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                         fc="none", ec=ec, lw=0.6, ls=(0, (3, 2)), zorder=1))
        if title:
            self.text(x + 0.06, y + h - 0.1, title, size=6, weight="bold", ha="left")
        return Box(x, y, w, h)

    def text(self, x, y, s, size=6, weight="normal", color=INK, ha="center", va="center",
             mono=False, style="normal", spacing=1.25, z=6, **kw):
        return self.ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
                            family=self.mono_family if mono else None, fontstyle=style,
                            linespacing=spacing, zorder=z, **kw)

    def mono(self, x, y, runs, size=5, va="center"):
        """Left-aligned monospace line from (text, colour[, bold]) runs; returns end x."""
        step = 0.602 * size / 72  # advance width of Menlo / DejaVu Sans Mono per em
        for run in runs:
            s, color = run[0], run[1]
            bold = run[2] if len(run) > 2 else False
            self.ax.text(x, y, s, fontsize=size, family=self.mono_family, color=color, ha="left",
                         va=va, fontweight="bold" if bold else "normal", zorder=6)
            x += len(s) * step
        return x

    def arrow(self, points, color=LINE, lw=0.7, dashed=False, head=True, scale=6.5, z=3):
        ls = (0, (2.2, 1.4)) if dashed else "-"
        pts = list(points)
        for a, b in zip(pts[:-2], pts[1:-1]):
            self.ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls,
                                    zorder=z, solid_capstyle="butt"))
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if head else "-",
                                          mutation_scale=scale, color=color, lw=lw, ls=ls,
                                          shrinkA=0, shrinkB=0, zorder=z))

    def connect(self, a: Box, b: Box, color=LINE, dashed=False, label=None, label_dy=0.07):
        """Arrow between facing edges. Straight if aligned, else an orthogonal elbow."""
        if b.x >= a.x + a.w:              # b to the right
            p, q = a.right, b.left
            pts = [p, q] if abs(p[1] - q[1]) < 1e-6 else [p, ((p[0] + q[0]) / 2, p[1]),
                                                           ((p[0] + q[0]) / 2, q[1]), q]
        elif b.y + b.h <= a.y:            # b below
            p, q = a.bottom, b.top
            pts = [p, q] if abs(p[0] - q[0]) < 1e-6 else [p, (p[0], (p[1] + q[1]) / 2),
                                                           (q[0], (p[1] + q[1]) / 2), q]
        elif b.y >= a.y + a.h:            # b above
            p, q = a.top, b.bottom
            pts = [p, q] if abs(p[0] - q[0]) < 1e-6 else [p, (p[0], (p[1] + q[1]) / 2),
                                                           (q[0], (p[1] + q[1]) / 2), q]
        else:                             # b to the left
            p, q = a.left, b.right
            pts = [p, q]
        self.arrow(pts, color=color, dashed=dashed)
        if label:
            mx = (pts[0][0] + pts[-1][0]) / 2
            my = (pts[0][1] + pts[-1][1]) / 2
            self.text(mx, my + label_dy, label, size=5, color=MUTE)
        return pts

    def trapezoid(self, x, yc, w, h_left, h_right, kind="train", lw=0.8, label=None,
                  label_size=6.5):
        """Projection drawn as a trapezoid: wide->narrow = down-projection, narrow->wide = up."""
        from matplotlib.patches import Polygon

        edge, fill = self.kinds[kind]
        pts = [(x, yc - h_left / 2), (x + w, yc - h_right / 2), (x + w, yc + h_right / 2),
               (x, yc + h_left / 2)]
        self.ax.add_patch(Polygon(pts, closed=True, fc=fill, ec=edge, lw=lw, joinstyle="round",
                                  zorder=2))
        if label:
            self.text(x + w / 2, yc, label, size=label_size, weight="bold")
        return Box(x, yc - max(h_left, h_right) / 2, w, max(h_left, h_right))

    def circle_op(self, x, y, symbol="+", r=0.06):
        self.ax.add_patch(Circle((x, y), r, fc="white", ec=LINE, lw=0.7, zorder=4))
        self.text(x, y, symbol, size=7, z=7)
        return Box(x - r, y - r, 2 * r, 2 * r)

    def legend(self, items, y=0.15, x=0.1, gap=0.25, size=5.5):
        """items: (kind, label) for boxes, or ("arrow:<hex>", label) / ("dot:<hex>", label)."""
        for kind, label in items:
            if kind.startswith("arrow:"):
                self.arrow([(x, y), (x + 0.22, y)], color=kind[6:])
                x += 0.27
            elif kind.startswith("dot:"):
                self.ax.add_patch(Circle((x + 0.05, y), 0.03, fc=kind[4:], ec="none"))
                x += 0.13
            else:
                edge, fill = self.kinds[kind]
                self.ax.add_patch(FancyBboxPatch((x, y - 0.055), 0.2, 0.11,
                                                 boxstyle="round,pad=0,rounding_size=0.025",
                                                 fc=fill, ec=edge, lw=0.7))
                x += 0.25
            t = self.text(x, y, label, size=size, ha="left")
            self.fig.canvas.draw()
            bb = t.get_window_extent().transformed(self.ax.transData.inverted())
            x = bb.x1 + gap

    def panel_label(self, x, y, letter, title=None):
        self.text(x, y, letter, size=9, weight="bold", ha="left", va="baseline")
        if title:
            self.text(x + 0.17, y, title, size=7, weight="bold", ha="left", va="baseline")

    def save(self, stem, formats=("pdf", "svg", "png"), dpi=600):
        figstyle.report_missing_glyphs(self.fig)
        paths = figstyle.save(self.fig, stem, formats=formats, dpi=dpi)
        plt.close(self.fig)
        return paths


if __name__ == "__main__":  # smoke test: python diagram.py /tmp/demo
    import sys

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "diagram_demo")
    d = Diagram(4.0, 1.6)
    a = d.box(0.1, 0.55, 0.9, 0.6, "data", title="Input", subtitle="tokens")
    b = d.box(1.4, 0.55, 1.0, 0.6, "model", title="Encoder", subtitle="frozen")
    c = d.box(2.8, 0.55, 1.0, 0.6, "train", title="Adapter", subtitle="rank 16")
    d.connect(a, b)
    d.connect(b, c)
    d.legend([("model", "Model"), ("train", "Trainable"), ("arrow:#E5761C", "Feedback")], y=0.2)
    d.save(out)
