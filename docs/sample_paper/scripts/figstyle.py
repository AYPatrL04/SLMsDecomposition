"""Journal-ready matplotlib defaults, palettes and export.

    import sys; sys.path.insert(0, "<skill>/scripts")
    import matplotlib.pyplot as plt
    import figstyle

    w, h = figstyle.setup("nature", width="double", height_mm=95, palette="xu2017-rsif")
    fig, axes = plt.subplots(1, 3, figsize=(w, h), layout="constrained")
    ...
    figstyle.panel_labels(fig, axes, "nature")
    figstyle.report_missing_glyphs(fig)      # boxes instead of arrows/symbols?
    figstyle.save(fig, "figures/fig2")      # fig2.pdf, fig2.svg, fig2.png

Needs matplotlib >= 3.6 (per-glyph font fallback). Nothing else.
"""

from __future__ import annotations

import colorsys
import json
import warnings
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
import sys as _sys  # noqa: E402
_sys.path.insert(0, str(HERE))
PALETTE_FILE = HERE.parent / "references" / "palettes.json"
MM = 1 / 25.4

from venues import VENUES  # noqa: E402  (widths in mm, type sizes in pt)

SANS = ["Helvetica", "Arial", "Helvetica Neue", "Liberation Sans", "Nimbus Sans", "TeX Gyre Heros"]
SERIF = ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "Liberation Serif",
         "STIXGeneral"]
MONO = ["Menlo", "DejaVu Sans Mono", "Consolas", "Liberation Mono", "Courier New"]
# Fonts appended after the chosen face so that symbols the face lacks (arrows, ∥, ≤, Greek)
# still render. Matplotlib >= 3.6 falls back glyph by glyph through font.family.
FALLBACK = ["DejaVu Sans", "STIXGeneral"]


# ----------------------------------------------------------------------------- fonts
def font_available(name: str) -> bool:
    try:
        font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
        return True
    except ValueError:
        return False


def pick_fonts(candidates) -> list[str]:
    found = [n for n in candidates if font_available(n)]
    return found + [f for f in FALLBACK if f not in found and font_available(f)]


def mono_font() -> str:
    return next((n for n in MONO if font_available(n)), "monospace")


# ----------------------------------------------------------------------------- setup
def figure_size(venue="nature", width="single", height_mm=None, aspect=0.62):
    """Return (width_in, height_in). `width` is a preset name or a number in mm."""
    v = VENUES[venue]
    if isinstance(width, (int, float)):
        w_mm = float(width)
    elif width in v["widths"]:
        w_mm = v["widths"][width]
    else:
        raise ValueError(f"{venue} has widths {sorted(v['widths'])}; or pass a number in mm")
    h_mm = height_mm if height_mm is not None else w_mm * aspect
    return w_mm * MM, h_mm * MM


def setup(venue="nature", width="single", height_mm=None, aspect=0.62, palette=None,
          family=None, spines="open"):
    """Apply venue rcParams and return the exact figure size in inches.

    family: "sans" | "serif" | explicit font name; default from the venue.
    palette: a palette id from palettes.json or a list of hex colours, used as the cycle.
    spines: "open" (left/bottom only) or "box".
    """
    v = VENUES[venue]
    fam = family or v["family"]
    if fam == "sans":
        fonts = pick_fonts(SANS)
    elif fam == "serif":
        fonts = pick_fonts(SERIF)
    else:
        fonts = pick_fonts([fam])
    if not fonts:
        fonts = ["DejaVu Sans"]
    main = fonts[0]
    if main in FALLBACK:
        warnings.warn(f"None of the preferred {fam} fonts is installed; using {main}.")
    base, small = v["base"], v["small"]
    open_spines = spines == "open"
    mpl.rcParams.update({
        "font.family": fonts,
        "font.size": base,
        "mathtext.fontset": "custom",
        "mathtext.rm": main,
        "mathtext.it": f"{main}:italic",
        "mathtext.bf": f"{main}:bold",
        "mathtext.cal": f"{main}:italic",  # unset, it resolves to a cursive system font
        "mathtext.sf": main,
        "mathtext.tt": mono_font(),
        "mathtext.default": "it",
        "mathtext.fallback": "stixsans",
        "axes.labelsize": base,
        "axes.titlesize": base,
        "axes.titleweight": "normal",
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#222222",
        "axes.labelcolor": "#222222",
        "axes.spines.top": not open_spines,
        "axes.spines.right": not open_spines,
        "axes.labelpad": 3,
        "xtick.labelsize": small,
        "ytick.labelsize": small,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": small,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "patch.linewidth": 0.6,
        "errorbar.capsize": 1.5,
        "grid.linewidth": 0.4,
        "grid.color": "#E3E3E3",
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
    })
    if palette is not None:
        colors = palette if isinstance(palette, (list, tuple)) else load_palette(palette)["colors"]
        mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=list(colors))
    setup.venue = venue
    return figure_size(venue, width, height_mm, aspect)


# ----------------------------------------------------------------------------- panel labels
def _format_label(i, style):
    letter = chr(ord("a") + i)
    if style == "lower_bold":
        return letter, {"fontweight": "bold"}
    if style == "upper_bold":
        return letter.upper(), {"fontweight": "bold"}
    if style == "paren_italic":
        return f"({letter})", {"fontstyle": "italic"}
    return f"({letter})", {}


def panel_labels(fig, axes, venue=None, start=0, pad_pt=2.0, labels=None):
    """Place panel letters at the top-left of each axes' full extent (incl. tick labels).

    Call after the layout is final (after all plotting). The letters align to the left of
    each panel's y-axis label and sit on a common baseline per row.
    """
    venue = venue or getattr(setup, "venue", "nature")
    v = VENUES[venue]
    axes = list(getattr(axes, "flat", axes)) if not isinstance(axes, mpl.axes.Axes) else [axes]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    tops = {}
    boxes = []
    for ax in axes:
        bb = ax.get_tightbbox(renderer)
        x0, y1 = inv.transform((bb.x0, bb.y1))
        row = round(ax.get_position().y1, 2)
        tops[row] = max(tops.get(row, 0), y1)
        boxes.append((ax, x0, row))
    pad = pad_pt / 72 / fig.get_figheight()
    out = []
    for i, (ax, x0, row) in enumerate(boxes):
        text, style = (labels[i], {"fontweight": "bold"}) if labels else _format_label(
            start + i, v["label_style"])
        t = fig.text(max(x0, 0.002), min(tops[row] + pad, 0.998), text, fontsize=v["label"],
                     ha="left", va="top" if tops[row] + pad > 0.98 else "bottom", **style)
        t.set_in_layout(False)
        out.append(t)
    return out


# ----------------------------------------------------------------------------- palettes
def load_palette(pid: str) -> dict:
    data = json.loads(PALETTE_FILE.read_text())
    for p in data["palettes"]:
        if p["id"] == pid:
            return p
    raise KeyError(f"No palette {pid!r}; ids: {[p['id'] for p in data['palettes']]}")


def colors(pid: str, n: int | None = None) -> list[str]:
    cs = load_palette(pid)["colors"]
    return cs[:n] if n else cs


def tint(hex_color: str, amount: float = 0.85) -> str:
    """Mix toward white. amount=0.85 gives a pale fill suitable for diagram boxes."""
    r, g, b = mpl.colors.to_rgb(hex_color)
    return mpl.colors.to_hex((r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount))


def shade(hex_color: str, amount: float = 0.25) -> str:
    """Darken by reducing HLS lightness; for edges or text in the series colour."""
    h, l, s = colorsys.rgb_to_hls(*mpl.colors.to_rgb(hex_color))
    return mpl.colors.to_hex(colorsys.hls_to_rgb(h, max(0, l * (1 - amount)), s))


# ----------------------------------------------------------------------------- checks and export
def report_missing_glyphs(fig, verbose=True) -> dict[str, set[str]]:
    """Find characters no font in the text's family list can draw (they render as boxes)."""
    missing: dict[str, set[str]] = {}
    cache: dict[str, set[int]] = {}

    def charmap(path):
        if path not in cache:
            cache[path] = set(FT2Font(path).get_charmap())
        return cache[path]

    for t in fig.findobj(Text):
        s = t.get_text()
        if not s or not t.get_visible():
            continue
        if s.count("$") >= 2:  # mathtext is rendered by its own font set
            s = "".join(part for i, part in enumerate(s.split("$")) if i % 2 == 0)
        props = t.get_fontproperties()
        families = props.get_family()
        paths = []
        for fam in families:
            fp = props.copy()
            fp.set_family(fam)
            try:
                paths.append(font_manager.findfont(fp, fallback_to_default=False))
            except ValueError:
                continue
        if not paths:
            continue
        for ch in set(s):
            if ch.isspace():
                continue
            if not any(ord(ch) in charmap(p) for p in paths):
                missing.setdefault(ch, set()).add(s[:40])
    if verbose:
        if missing:
            for ch, where in missing.items():
                print(f"MISSING GLYPH {ch!r} (U+{ord(ch):04X}) in: {sorted(where)[:3]}")
        else:
            print("glyphs: all characters covered")
    return missing


def save(fig, stem, formats=("pdf", "svg", "png"), dpi=600, transparent=False):
    """Save at the exact figure size (no bbox cropping, so the width stays the venue width)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        path = stem.with_suffix(f".{ext}")
        fig.savefig(path, dpi=dpi if ext in ("png", "tif", "tiff", "jpg") else None,
                    facecolor="none" if transparent else "white", transparent=transparent,
                    metadata={"Creator": "scientific-figures skill"} if ext in ("pdf", "svg")
                    else None)
        paths.append(path)
    w, h = fig.get_size_inches()
    print(f"saved {', '.join(p.name for p in paths)}  ({w / MM:.1f} x {h / MM:.1f} mm)")
    return paths
