#!/usr/bin/env python3
"""Export report/REPORT.md to HTML and PDF."""

from __future__ import annotations

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


CSS = """
@page {
  size: A4;
  margin: 2cm 1.8cm;
}
body {
  font-family: Helvetica, Arial, sans-serif;
  font-size: 10.5pt;
  line-height: 1.4;
  color: #1a1a1a;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 18pt;
  border-bottom: 2px solid #333;
  padding-bottom: 6px;
  page-break-after: avoid;
}
h2 {
  font-size: 13pt;
  margin-top: 18pt;
  margin-bottom: 8pt;
  color: #222;
  page-break-after: avoid;
  -pdf-keep-with-next: true;
}
h3 {
  font-size: 11pt;
  margin-top: 14pt;
  margin-bottom: 6pt;
  page-break-after: avoid;
  -pdf-keep-with-next: true;
}
p, ul, ol { margin: 6pt 0 10pt 0; }
ul, ol { padding-left: 18pt; }

.table-block {
  page-break-inside: avoid;
  margin: 8pt 0 14pt 0;
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 8.5pt;
  table-layout: fixed;
}
thead { display: table-header-group; }
tbody { display: table-row-group; }
tr { page-break-inside: avoid; }
th, td {
  border: 1px solid #bbb;
  padding: 4pt 5pt;
  text-align: left;
  vertical-align: top;
  word-wrap: break-word;
  overflow-wrap: break-word;
}
th { background: #ececec; font-weight: bold; }

code, pre { font-family: Courier, monospace; font-size: 8.5pt; }
pre {
  background: #f4f4f4;
  padding: 8pt;
  page-break-inside: avoid;
}
blockquote {
  border-left: 3px solid #ccc;
  margin: 8pt 0;
  padding-left: 10pt;
  color: #444;
}
"""


def _wrap_cell_slashes(html: str) -> str:
    """Break long repo paths at slashes for PDF layout."""

    def repl(match: re.Match) -> str:
        tag, content = match.group(1), match.group(2)
        if "/" in content and len(content) > 10:
            content = content.replace("/", "<br/>")
        return f"<{tag}>{content}</{tag}>"

    return re.sub(r"<(td|th)>(.*?)</\1>", repl, html)


def _colgroup_for_table(table_html: str) -> str:
    """Insert col widths based on column count."""
    header = re.search(r"<thead>.*?<tr>(.*?)</tr>", table_html, re.DOTALL)
    if not header:
        return table_html
    n = len(re.findall(r"<th>", header.group(1)))
    if n == 5:
        widths = ["13%", "15%", "30%", "13%", "11%"]
    elif n == 4:
        widths = ["8%", "38%", "14%", "40%"]
    elif n == 6:
        widths = ["16%", "14%", "14%", "10%", "14%", "14%"]
    elif n == 2:
        widths = ["28%", "72%"]
    else:
        w = f"{100 // n}%"
        widths = [w] * n
    cols = "".join(f'<col style="width:{w};"/>' for w in widths)
    return table_html.replace("<table>", f"<table><colgroup>{cols}</colgroup>", 1)


def fix_tables(html: str) -> str:
    def wrap(match: re.Match) -> str:
        table = _colgroup_for_table(match.group(0))
        return f'<div class="table-block">{table}</div>'

    return re.sub(r"<table>.*?</table>", wrap, html, flags=re.DOTALL)


def md_to_html(md_path: str) -> str:
    import markdown
    with open(md_path, encoding="utf-8") as f:
        text = f.read()
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "toc"],
    )
    body = fix_tables(body)
    body = _wrap_cell_slashes(body)
    title = os.path.splitext(os.path.basename(md_path))[0]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{title}</title>
  <style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""


def html_to_pdf(html: str, pdf_path: str) -> bool:
    try:
        from xhtml2pdf import pisa
    except ImportError:
        return False
    with open(pdf_path, "wb") as out:
        status = pisa.CreatePDF(html, dest=out, encoding="utf-8")
    return not status.err


def main():
    p = argparse.ArgumentParser(description="Export REPORT.md to HTML/PDF")
    p.add_argument("--input", default="report/REPORT.md")
    p.add_argument("--html", default="report/REPORT.html")
    p.add_argument("--pdf", default="report/REPORT.pdf")
    p.add_argument("--no-pdf", action="store_true")
    args = p.parse_args()

    md_path = os.path.join(ROOT, args.input)
    html_path = os.path.join(ROOT, args.html)
    pdf_path = os.path.join(ROOT, args.pdf)

    if not os.path.isfile(md_path):
        print(f"Not found: {md_path}", file=sys.stderr)
        sys.exit(1)

    try:
        import markdown  # noqa: F401
    except ImportError:
        print("Install: pip install markdown", file=sys.stderr)
        sys.exit(1)

    html = md_to_html(md_path)
    os.makedirs(os.path.dirname(html_path), exist_ok=True)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML: {html_path}")

    if args.no_pdf:
        return

    if html_to_pdf(html, pdf_path):
        print(f"PDF:  {pdf_path}")
        return

    print("PDF export skipped (install: pip install xhtml2pdf)")
    print("Alternative: open the HTML file in a browser → Print → Save as PDF")


if __name__ == "__main__":
    main()
