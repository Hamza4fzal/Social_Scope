"""Turn results into a downloadable report (one HTML file + a Markdown summary).

A report is just a list of Sections. Every report automatically ends with
the data limitations, so results are never shared without their caveats.
"""

import html
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

import config


@dataclass
class Section:
    title: str
    text: list[str] = field(default_factory=list)  # paragraphs
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)  # (caption, table)
    charts: list[tuple[str, object]] = field(default_factory=list)  # (caption, plotly figure)


def _with_limitations(sections: list[Section]) -> list[Section]:
    return sections + [Section("Data limitations", text=config.LIMITATIONS)]


CSS = """
body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;max-width:1080px;margin:0 auto;
     padding:32px 20px;color:#1d1b2f;background:#fff;line-height:1.55}
.hero{background:linear-gradient(120deg,#3b2fc9,#6a4ce2 50%,#257de0);color:#fff;border-radius:18px;
      padding:28px 32px;margin-bottom:28px}
.hero h1{margin:0 0 6px;font-size:30px}.hero p{margin:0;opacity:.85}
h2{font-size:20px;margin-top:40px;padding-bottom:6px;border-bottom:2px solid #ecebf7}
table{border-collapse:collapse;font-size:13px;margin:8px 0 22px;width:100%;display:block;overflow-x:auto}
th,td{border-bottom:1px solid #ecebf7;padding:6px 10px;text-align:left;white-space:nowrap}
th{color:#6b6890;font-weight:600} td{font-variant-numeric:tabular-nums}
.caption{font-weight:600;margin-top:18px}
.limits{background:#fff8e6;border-left:4px solid #f2a600;padding:12px 18px 12px 34px;border-radius:8px}
"""


def build_html(sections: list[Section]) -> str:
    """A single self-contained HTML file (Plotly's JavaScript is embedded once)."""
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
           f"<title>SocialScope report</title><style>{CSS}</style></head><body>",
           "<div class='hero'><h1>SocialScope report</h1>"
           f"<p>Generated {datetime.now():%d %B %Y, %H:%M} · {html.escape(config.PROVENANCE_NOTE)}</p></div>"]
    plotly_js_added = False
    for s in _with_limitations(sections):
        out.append(f"<h2>{html.escape(s.title)}</h2>")
        if s.title == "Data limitations":
            out.append("<ul class='limits'>" + "".join(f"<li>{html.escape(t)}</li>" for t in s.text) + "</ul>")
        else:
            out += [f"<p>{html.escape(t)}</p>" for t in s.text]
        for caption, table in s.tables:
            out.append(f"<div class='caption'>{html.escape(caption)}</div>")
            out.append(table.to_html(index=False, border=0, float_format=lambda v: f"{v:,.4g}"))
        for caption, fig in s.charts:
            out.append(f"<div class='caption'>{html.escape(caption)}</div>")
            out.append(fig.to_html(full_html=False, include_plotlyjs=not plotly_js_added))
            plotly_js_added = True
    return "\n".join(out + ["</body></html>"])


def build_markdown(sections: list[Section]) -> str:
    """Plain-text summary (tables included; charts only in the HTML version)."""
    lines = ["# SocialScope report", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", ""]
    for s in _with_limitations(sections):
        lines += [f"## {s.title}", ""]
        bullet = "- " if s.title == "Data limitations" else ""
        lines += [bullet + t for t in s.text] + [""]
        for caption, table in s.tables:
            lines += [f"**{caption}**", "", markdown_table(table), ""]
    return "\n".join(lines)


def markdown_table(table: pd.DataFrame, max_rows: int = 30) -> str:
    """A DataFrame as a Markdown table."""
    table = table.head(max_rows).astype(str)
    rows = [list(table.columns), ["---"] * table.shape[1], *table.to_numpy().tolist()]
    return "\n".join("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows)
