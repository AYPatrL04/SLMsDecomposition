"""Plan Section 46, U0: the visualiser. Renders graphs from the unified graph builder (unified.to_json) as one
self-contained HTML page. Each step is a box in its dependency layer, showing its operation, value and the IR lines
(with their source sentence) it rests on. Arrows show which steps feed which, and the answer step is outlined. An
optional per-step "weak" flag marks the step the verifier trusts least.

    python experiments/10-unified/analysis/render_graph.py runs/local/u0-examples.json runs/local/u0-viewer.html
"""
import argparse
import html
import json
from pathlib import Path

BOX_W, BOX_H, GAP_X, GAP_Y, PAD = 210, 64, 60, 18, 20


def layers(steps):
    depth = {}
    for s in steps:
        depth[s["id"]] = 1 + max((depth[i] for i in s["inputs"]), default=-1)
    out = {}
    for s in steps:
        out.setdefault(depth[s["id"]], []).append(s)
    return [out[k] for k in sorted(out)]


def label(s):
    """(operation, what the step is about, its value)."""
    fact = s.get("id") if s["op"] in ("given", "apply_rule") else None
    detail = {"anchor": s.get("holder"), "update": s.get("holder"), "compose": s.get("person"),
              "read": s.get("question"), "calculate": f"calculator {s.get('calculator')}",
              "compare": "difference", "name": "relation", "lookup": "query"}.get(s["op"], fact)
    value = s.get("value")
    return s["op"], detail or "", "" if value is None else f"= {value}"


def svg(graph):
    cols = layers(graph["steps"])
    pos = {}
    height = max((len(c) for c in cols), default=1) * (BOX_H + GAP_Y) + PAD * 2
    width = len(cols) * (BOX_W + GAP_X) + PAD * 2
    parts = []
    for x, col in enumerate(cols):
        for y, s in enumerate(col):
            pos[s["id"]] = (PAD + x * (BOX_W + GAP_X), PAD + y * (BOX_H + GAP_Y))
    for s in graph["steps"]:
        x2, y2 = pos[s["id"]]
        for i in s["inputs"]:
            x1, y1 = pos[i]
            parts.append(f'<line x1="{x1 + BOX_W}" y1="{y1 + BOX_H / 2}" x2="{x2}" y2="{y2 + BOX_H / 2}" class="e" '
                         'marker-end="url(#a)"/>')
    for s in graph["steps"]:
        x, y = pos[s["id"]]
        op, text, value = label(s)
        method = s.get("method", ("code" if s.get("formal", True) else "model"))
        cls = "b" + (" ans" if s["id"] == graph["answer_step"] else "") + (" weak" if s.get("weak") else "") + \
            (" neural" if method == "model" else "")
        lines = "; ".join(f'S{graph["lines"][i]["source"]}' if graph["lines"][i]["source"] is not None else "–"
                          for i in s["lines"])
        parts.append(f'<g><title>{html.escape(" | ".join(graph["lines"][i]["text"] for i in s["lines"]))}</title>'
                     f'<rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="6" class="{cls}"/>'
                     f'<text x="{x + 8}" y="{y + 18}" class="op">{html.escape(op)}'
                     f' ({method})</text>'
                     f'<text x="{x + 8}" y="{y + 34}" class="t">{html.escape(text[:30])}</text>'
                     f'<text x="{x + 8}" y="{y + 52}" class="t"><tspan font-weight="600">{html.escape(str(value)[:20])}</tspan>'
                     f'<tspan class="s" dx="8">{html.escape(("from " + lines) if lines else "")[:24]}</tspan></text></g>')
    return (f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">'
            '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" class="m"/></marker></defs>' + "".join(parts) + "</svg>")


def page(graphs):
    blocks = []
    for name, g in graphs.items():
        lines = "".join(f'<li><span class="k">{html.escape(l["kind"])}</span> S{l["source"]}: {html.escape(l["text"])}</li>'
                        for l in g["lines"][:40])
        more = f'<li>… {len(g["lines"]) - 40} more lines</li>' if len(g["lines"]) > 40 else ""
        answer = next((s.get("value") for s in g["steps"] if s["id"] == g["answer_step"]), None)
        status = g.get("status")
        shown = html.escape(status if status else str(answer))
        blocks.append(f'<section><h2>{html.escape(name)}</h2><p class="q">{html.escape(g["question"])} '
                      f'→ <b>{shown}</b></p><div class="scroll">{svg(g)}</div>'
                      f'<details><summary>IR lines ({len(g["lines"])})</summary><ul>{lines}{more}</ul></details></section>')
    return ("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Step graphs</title><style>"
            ":root{--bg:#f7f6f3;--ink:#1d1c1a;--muted:#6b6862;--box:#fff;--rule:#cfcac2;--ans:#2f5d8a;--neural:#a6453b;--weak:#c98a1b}"
            "@media (prefers-color-scheme: dark){:root{--bg:#171513;--ink:#ece8e1;--muted:#a19c93;--box:#22201d;--rule:#45413b;--ans:#7fa7d1;--neural:#d98074;--weak:#e0b050}}"
            "body{margin:0;padding:16px;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}"
            "h1{font-size:22px}h2{font-size:18px;margin:24px 0 4px}.q{color:var(--muted);margin:0 0 8px}"
            ".scroll{overflow-x:auto}.b{fill:var(--box);stroke:var(--rule)}.ans{stroke:var(--ans);stroke-width:2.5}"
            ".neural{stroke:var(--neural)}.weak{stroke:var(--weak);stroke-width:3}.e{stroke:var(--muted)}.m{fill:var(--muted)}"
            ".op{font:600 12px system-ui;fill:var(--ink)}.t{font:12px system-ui;fill:var(--ink)}.s{font:11px system-ui;fill:var(--muted)}"
            ".k{display:inline-block;min-width:70px;color:var(--muted)}ul{font-size:13px}</style>"
            "<h1>One graph builder, five tasks</h1><p class=q>Boxes are steps (child problems); arrows feed values forward; "
            "the outlined box gives the answer; red outline = model step; amber outline = stop trigger. Hover a box for the IR lines it rests on.</p>"
            + "".join(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=12, help="Maximum run traces to render")
    args = parser.parse_args()
    graphs = json.loads(args.input.read_text())
    if isinstance(graphs, list):
        examples = {}
        for record in [r for r in graphs if "graph" in r][:args.limit]:
            graph = record["graph"]
            pointer = record.get("pointer")
            if record.get("stopped"):
                graph["status"] = f"Stopped at {pointer} ({record['stopped']})"
            elif record.get("error"):
                graph["status"] = record["error"]
            events = {e["id"]: e for e in record["events"]}
            for step in graph["steps"]:
                sid = f"step:{step['id']}"
                step["weak"] = sid == pointer
                step["method"] = ("model" if "text" in events[sid] else "code") if sid in events else "pending"
            examples[record["id"]] = graph
        graphs = examples
    args.output.write_text(page(graphs))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
