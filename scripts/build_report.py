from __future__ import annotations
import argparse, os, shutil, subprocess, sys
from pathlib import Path
import markdown, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSS = """@page{size:A4;margin:18mm}
body{font:11pt/1.5 'Helvetica Neue',Arial,sans-serif;color:#111}
h1{font-size:20pt;border-bottom:3px solid #d98300;padding-bottom:6px}h2{font-size:14pt;margin-top:22px;border-left:5px solid #0f8f7e;padding-left:8px}h3{font-size:12pt}
table{border-collapse:collapse;width:100%;font-size:8.5pt;margin:8px 0;page-break-inside:auto}tr{page-break-inside:avoid}
th,td{border:1px solid #bbb;padding:3px 5px;text-align:left}th{background:#eef2f7}
img{max-width:100%;display:block;margin:8px auto}code{background:#f3f3f3;padding:0 3px;font-size:9.5pt}pre{background:#f3f3f3;padding:8px;font-size:8.5pt;white-space:pre-wrap}
.cap{font-size:9pt;color:#555;text-align:center}
.katex-display{background:#fbf6ea;border-left:4px solid #d98300;padding:8px 14px;margin:10px 0;text-align:center}
.katex{font-size:1.02em}"""


def appendix() -> str:
    p = Path(os.environ.get("HELIO_OUT", ROOT / "outputs")) / "catalogue.csv"
    if not p.exists(): return ""
    c = pd.read_csv(p)
    cols = [x for x in ["id", "start", "end", "duration_h", "type", "max_V", "max_Np", "max_Tp", "max_B", "min_Bz", "dst_min_window", "dst_class", "geoeffective"] if x in c]
    c = c.sort_values("peak_score_ensemble", ascending=False).head(50)[cols].round(1)
    return ("\n\n<div style='page-break-before:always'></div>\n\n## Appendix A. Catalogue of anomalous intervals\n\n"
            "Top 50 of 346 intervals ranked by ensemble score (full catalogue: `outputs/catalogue.csv`).\n\n"
            + c.to_markdown(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("md", nargs="?", default=str(ROOT / "report/report.md")); ap.add_argument("-o", "--out"); ap.add_argument("--no-appendix", action="store_true")
    a = ap.parse_args(); src = Path(a.md); out = Path(a.out) if a.out else src.with_suffix(".pdf")
    text = src.read_text(encoding="utf-8")
    if not a.no_appendix:
        try: text += appendix()
        except ImportError: print("pip install tabulate to auto-append the catalogue table", file=sys.stderr)
    html = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists", "toc"])
    katex_head = ('<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">'
                  '<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>')
    katex_body = ('<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>'
                  '<script>renderMathInElement(document.body,{delimiters:['
                  '{left:"$$",right:"$$",display:true},{left:"\\[",right:"\\]",display:true},'
                  '{left:"$",right:"$",display:false},{left:"\\(",right:"\\)",display:false}]});</script>')
    full = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style>{katex_head}</head>"
            f"<body>{html}{katex_body}</body></html>")
    tmp = src.parent / "_report_tmp.html"; tmp.write_text(full, encoding="utf-8")
    try:
        if shutil.which("wkhtmltopdf"):
            subprocess.run(["wkhtmltopdf", "--quiet", "--enable-local-file-access", "-s", "A4", "-T", "16mm", "-B", "16mm", "-L", "16mm", "-R", "16mm",
                            "--footer-center", "[page]/[topage]", "--footer-font-size", "8", str(tmp), str(out)], check=True)
        elif shutil.which("pandoc"):
            subprocess.run(["pandoc", str(src), "-o", str(out), "--pdf-engine=xelatex", "-V", "geometry:margin=2cm", "--resource-path", str(src.parent)], check=True)
        else:
            chrome = next((p for p in [
                os.environ.get("CHROME_BIN"),
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            ] if p and Path(p).exists()), None)
            if not chrome:
                sys.exit("Need wkhtmltopdf, pandoc+xelatex, or Chrome/Edge for PDF output.")
            subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            "--virtual-time-budget=20000", "--allow-file-access-from-files",
                            f"--print-to-pdf={out.resolve()}", str(tmp.resolve())], check=True)
    finally:
        tmp.unlink(missing_ok=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
