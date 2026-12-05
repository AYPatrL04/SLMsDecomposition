"""Venue presets shared by figstyle.py and check_figure.py (no dependencies).

See references/venues.md for sources and caveats.
"""

# widths in mm; type sizes in pt (base = axis labels/body, small = ticks/legend, label = panel letters)
VENUES = {
    "nature":   dict(widths=dict(single=89, onehalf=120, double=183), base=7, small=6, label=8,
                     label_style="lower_bold", family="sans"),
    "science":  dict(widths=dict(single=57, onehalf=121, double=184), base=7, small=6, label=8,
                     label_style="upper_bold", family="sans"),
    "cell":     dict(widths=dict(single=85, onehalf=114, double=174), base=7, small=6, label=8,
                     label_style="upper_bold", family="sans"),
    "pnas":     dict(widths=dict(single=87, onehalf=114, double=178), base=7, small=6, label=8,
                     label_style="upper_bold", family="sans"),
    "elsevier": dict(widths=dict(single=90, onehalf=140, double=190), base=8, small=7, label=9,
                     label_style="paren_lower", family="sans"),
    "rsif":     dict(widths=dict(single=84, double=174), base=8, small=7, label=9,
                     label_style="paren_italic", family="serif"),
    "ieee":     dict(widths=dict(single=88.9, double=181.9), base=8, small=8, label=9,
                     label_style="paren_lower", family="serif"),
    "acm":      dict(widths=dict(single=84.7, double=177.8), base=8, small=7, label=8,
                     label_style="paren_lower", family="sans"),
    "neurips":  dict(widths=dict(single=139.7, double=139.7), base=8, small=7, label=9,
                     label_style="paren_lower", family="sans"),
    "iclr":     dict(widths=dict(single=139.7, double=139.7), base=8, small=7, label=9,
                     label_style="paren_lower", family="sans"),
    "icml":     dict(widths=dict(single=82.6, double=171.5), base=8, small=7, label=9,
                     label_style="paren_lower", family="sans"),
    "cvpr":     dict(widths=dict(single=82.6, double=174.6), base=8, small=7, label=9,
                     label_style="paren_lower", family="sans"),
    "acl":      dict(widths=dict(single=77, double=160), base=8, small=7, label=9,
                     label_style="paren_lower", family="sans"),
    "slides":   dict(widths=dict(single=254, double=254), base=16, small=14, label=18,
                     label_style="upper_bold", family="sans"),
}
