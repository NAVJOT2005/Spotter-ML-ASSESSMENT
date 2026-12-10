"""Render reports/REPORT.md to reports/REPORT.pdf with headless Chrome.

Run with:  python reports/build_report.py

The report uses a small Markdown subset (headings, paragraphs, lists, pipe
tables, images, fenced code), so this script parses it directly and needs no
extra Python package. Chrome or Edge prints the HTML to PDF.
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
SOURCE = REPORTS / "REPORT.md"
TARGET_HTML = REPORTS / "report.html"
TARGET_PDF = REPORTS / "REPORT.pdf"

BULLET = re.compile(r"^[-*]\s+(.*)$")
ORDERED = re.compile(r"^\d+\.\s+(.*)$")
HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
SEPARATOR = re.compile(r"^\|[\s:\-|]+\|$")

BROWSERS = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path("/usr/bin/google-chrome"),
    Path("/usr/bin/chromium"),
)

CSS = """
@page { size: A4; margin: 17mm 16mm 16mm 16mm; }
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 10.5pt;
  line-height: 1.52;
  color: #1d2b2f;
  -webkit-print-color-adjust: exact;
}
main { max-width: 100%; }
h1, h2, h3, h4 {
  font-family: "Segoe UI", Helvetica, Arial, sans-serif;
  color: #064a56;
  line-height: 1.2;
}
h1 { font-size: 23pt; margin: 0 0 4mm 0; letter-spacing: -0.4pt; }
h1 + p { font-size: 11pt; color: #455a60; margin-top: 0; }
h2 {
  font-size: 14pt;
  margin: 9mm 0 3mm 0;
  padding-bottom: 1.6mm;
  border-bottom: 1.2pt solid #cfe0e3;
  page-break-after: avoid;
}
h2:first-of-type { page-break-before: avoid; }
h3 { font-size: 11.5pt; margin: 6mm 0 2mm 0; page-break-after: avoid; }
p { margin: 0 0 3mm 0; }
ul, ol { margin: 0 0 3.5mm 0; padding-left: 6mm; }
li { margin-bottom: 1.4mm; }
strong { color: #0f2a30; }
a { color: #0b6b7a; text-decoration: none; }
code {
  font-family: "Consolas", "SFMono-Regular", monospace;
  font-size: 9pt;
  background: #eef3f4;
  padding: 0.4mm 1.2mm;
  border-radius: 1.5pt;
}
pre {
  background: #f4f7f8;
  border-left: 2.5pt solid #064a56;
  padding: 3mm 4mm;
  overflow-x: auto;
  page-break-inside: avoid;
}
pre code { background: none; padding: 0; font-size: 8.8pt; line-height: 1.45; }
table {
  width: 100%;
  border-collapse: collapse;
  font-family: "Segoe UI", Helvetica, Arial, sans-serif;
  font-size: 8.6pt;
  margin: 2mm 0 5mm 0;
  page-break-inside: avoid;
}
th, td {
  border-bottom: 0.6pt solid #dbe5e7;
  padding: 1.7mm 2mm;
  text-align: left;
  vertical-align: top;
}
th {
  background: #eef4f5;
  color: #064a56;
  font-weight: 600;
  border-bottom: 0.9pt solid #b9cdd1;
}
tr:nth-child(even) td { background: #fafcfc; }
figure {
  margin: 4mm 0 6mm 0;
  page-break-inside: avoid;
  text-align: center;
}
figure img { max-width: 100%; border: 0.6pt solid #dbe5e7; }
figcaption {
  font-size: 8.4pt;
  color: #5a6f75;
  margin-top: 1.5mm;
  font-style: italic;
}
"""


def inline(text: str) -> str:
    """Inline Markdown: code, bold, italic, links."""
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<em>\1</em>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return text


def split_row(row: str) -> list[str]:
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def render_table(rows: list[str]) -> str:
    header = split_row(rows[0])
    body_rows = rows[2:] if len(rows) > 1 and SEPARATOR.match(rows[1]) else rows[1:]
    parts = ["<table><thead><tr>"]
    parts += [f"<th>{inline(cell)}</th>" for cell in header]
    parts.append("</tr></thead><tbody>")
    for row in body_rows:
        parts.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in split_row(row)) + "</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def render(markdown: str) -> str:
    lines = markdown.splitlines()
    out: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            out.append("<p>" + inline(" ".join(paragraph)) + "</p>")
            paragraph.clear()

    index = 0
    total = len(lines)
    while index < total:
        stripped = lines[index].strip()

        if not stripped:
            flush()
            index += 1
            continue

        if stripped.startswith("```"):
            flush()
            index += 1
            code: list[str] = []
            while index < total and not lines[index].strip().startswith("```"):
                code.append(lines[index])
                index += 1
            index += 1
            out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
            continue

        heading = HEADING.match(stripped)
        if heading:
            flush()
            level = len(heading.group(1))
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            index += 1
            continue

        image = IMAGE.match(stripped)
        if image:
            flush()
            alt, source = image.groups()
            out.append(
                f'<figure><img src="{source}" alt="{html.escape(alt)}">'
                f"<figcaption>{inline(alt)}</figcaption></figure>"
            )
            index += 1
            continue

        if stripped.startswith("|"):
            flush()
            table_rows: list[str] = []
            while index < total and lines[index].strip().startswith("|"):
                table_rows.append(lines[index].strip())
                index += 1
            out.append(render_table(table_rows))
            continue

        is_bullet = BULLET.match(stripped) is not None
        is_ordered = ORDERED.match(stripped) is not None
        if is_bullet or is_ordered:
            flush()
            tag = "ol" if is_ordered else "ul"
            pick = ORDERED if is_ordered else BULLET
            items: list[str] = []
            while index < total:
                match = pick.match(lines[index].strip())
                if not match:
                    break
                parts = [match.group(1).strip()]
                index += 1
                while index < total:
                    continuation = lines[index]
                    if not continuation.strip():
                        break
                    lead = continuation[: len(continuation) - len(continuation.lstrip())]
                    if lead and not pick.match(continuation.strip()) and not continuation.strip().startswith(("|", "#", "!", "```")):
                        parts.append(continuation.strip())
                        index += 1
                    else:
                        break
                items.append("<li>" + inline(" ".join(parts)) + "</li>")
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue

        paragraph.append(stripped)
        index += 1

    flush()
    return "\n".join(out)


def document(body: str, title: str) -> str:
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{html.escape(title)}</title>\n<style>{CSS}</style>\n</head>\n"
        f"<body><main>\n{body}\n</main></body>\n</html>\n"
    )


def find_browser() -> Path:
    for candidate in BROWSERS:
        if candidate.exists():
            return candidate
    for name in ("chrome", "google-chrome", "msedge", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise SystemExit(
        "Chrome or Edge not found. Open reports/report.html in a browser and print to PDF."
    )


def print_pdf(browser: Path) -> None:
    url = TARGET_HTML.resolve().as_uri()
    variants = (
        ["--headless=new", "--no-pdf-header-footer"],
        ["--headless=new", "--print-to-pdf-no-header"],
        ["--headless", "--print-to-pdf-no-header"],
    )
    last_error = ""
    for flags in variants:
        command = [
            str(browser),
            *flags,
            "--disable-gpu",
            "--run-all-compositor-stages-before-draw",
            "--virtual-time-budget=5000",
            f"--print-to-pdf={TARGET_PDF}",
            url,
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if TARGET_PDF.exists() and TARGET_PDF.stat().st_size > 20_000:
            return
        last_error = (result.stdout + result.stderr).strip()[-400:]
    raise SystemExit(f"PDF was not written. Browser said:\n{last_error}")


def main() -> None:
    markdown = SOURCE.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+(.*)$", markdown, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Report"
    TARGET_HTML.write_text(document(render(markdown), title), encoding="utf-8")
    if TARGET_PDF.exists():
        TARGET_PDF.unlink()
    print_pdf(find_browser())
    TARGET_HTML.unlink()
    size = TARGET_PDF.stat().st_size
    print(f"Wrote {TARGET_PDF.relative_to(PROJECT_ROOT)} ({size / 1024:.0f} kB) from {SOURCE.name}")


if __name__ == "__main__":
    main()
