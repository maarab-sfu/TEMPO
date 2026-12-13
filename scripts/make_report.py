"""Draw the figures of docs/report.md from the score files and print the report to docs/report.pdf.

    python scripts/make_report.py
"""
import json
from pathlib import Path
import re
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BROWSERS = ("C:/Program Files/Google/Chrome/Application/chrome.exe",
            "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome", "/usr/bin/chromium")
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})


def dots(target, rows, label, line, limit):
    """One line per method: (name, value, low, high, kind); kind is ours, reduced or other."""
    figure, axes = plt.subplots(figsize=(6.6, 0.33 * len(rows) + 1.0), dpi=200)
    for y, (_, value, low, high, kind) in enumerate(reversed(rows)):
        color = ORANGE if kind == "other" else BLUE
        axes.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        axes.plot(value, y, "o", ms=8, color=color if kind != "reduced" else "white", mec=color, mew=2, zorder=3)
        axes.text(high + limit * 0.012, y, f"{value:.1f}", va="center", color=INK)
    axes.axvline(line[0], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    axes.text(line[0], len(rows) - 0.35, line[1], color=MUTED, ha="center", va="bottom", fontsize=8)
    axes.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    axes.set(xlim=(0, limit), ylim=(-0.6, len(rows) - 0.4), xlabel=label)
    axes.grid(axis="x", color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    marks = [plt.Line2D([], [], marker="o", ls="", ms=7, color=c, mfc=f, mew=2) for c, f in
             ((BLUE, BLUE), (BLUE, "white"), (ORANGE, ORANGE))]
    figure.legend(marks, ["this system", "this system with a part removed", "comparison"], loc="lower center", ncol=3,
                  frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    figure.tight_layout()
    figure.savefig(target, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def figures():
    tracking = json.loads((ROOT / "outputs/chirla/scores_test.json").read_text(encoding="utf-8"))
    names = (("full", "Full system", "ours"), ("doubtful", "Follow-up: details when in doubt", "ours"),
             ("no_details", "without visual details", "reduced"),
             ("no_glimpses", "without glimpses", "reduced"), ("no_joining", "without joining", "reduced"),
             ("botsort_yolo11x", "BoT-SORT, large detector", "other"),
             ("botsort_yolo11n", "BoT-SORT, small detector", "other"))
    dots(DOCS / "figures/identity.png", [(n, tracking[k]["all"]["IDF1"], *tracking[k]["IDF1_95"], g) for k, n, g in names],
         "IDF1 on the CHIRLA test set (%), 95% interval", (42.54, "best published 42.5"), 100)
    scores = json.loads((ROOT / "outputs/questions/scores_test.json").read_text(encoding="utf-8"))["chirla"]
    names = (("notes", "Memory, read by the 3B model", "ours"), ("lookup", "Memory, read by a program", "ours"),
             ("notes:no_details", "3B, without visual details", "reduced"),
             ("notes:no_joining", "3B, without joining", "reduced"),
             ("notes:botsort_yolo11x", "3B reading BoT-SORT tracks", "other"),
             ("clip", "3B with 32 retrieved frames", "other"), ("uniform", "3B with 32 even frames", "other"),
             ("uniform7b", "7B with 32 even frames", "other"), ("blind", "3B, question only", "other"))
    dots(DOCS / "figures/questions.png",
         [(n, scores[k]["accuracy"], scores[k]["low"], scores[k]["high"], g) for k, n, g in names],
         "Right answers to 269 CHIRLA questions (%), 95% interval", (31.4, "chance 31.4"), 80)


def print_pdf():
    import mistune

    body = mistune.create_markdown(escape=False, plugins=["table"])((DOCS / "report.md").read_text(encoding="utf-8"))
    body = re.sub(r'<a href="[^":#]+">(.*?)</a>', r"\1", body)  # links to local files make no sense in a PDF
    style = """@page{size:A4;margin:17mm 18mm} body{font:10pt/1.42 'Segoe UI',sans-serif;color:#191919}
    h1{font-size:18pt;line-height:1.2;margin:0 0 4pt} h2{font-size:12.5pt;margin:13pt 0 4pt;break-after:avoid}
    h3{font-size:10.5pt;margin:9pt 0 3pt;break-after:avoid} p{margin:0 0 6pt} ul,ol{margin:0 0 6pt;padding-left:15pt}
    table{border-collapse:collapse;width:100%;font-size:8.6pt;margin:4pt 0 8pt;break-inside:avoid}
    th,td{border-bottom:.6pt solid #ddd;padding:2.5pt 5pt;text-align:left} th{border-bottom:1pt solid #191919}
    img{width:82%;display:block;margin:4pt auto} a{color:#1b64be;text-decoration:none} code{font-size:8.6pt}"""
    page = f"<!doctype html><meta charset=utf-8><base href='{DOCS.as_uri()}/'><title>Report</title>" \
           f"<style>{style}</style>{body}"
    browser = next(b for b in BROWSERS if Path(b).is_file())
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        source = Path(folder) / "report.html"
        source.write_text(page, encoding="utf-8")
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                        "--no-pdf-header-footer", f"--user-data-dir={folder}/profile",
                        f"--print-to-pdf={DOCS / 'report.pdf'}", source.as_uri()], check=True, capture_output=True)


if __name__ == "__main__":
    (DOCS / "figures").mkdir(exist_ok=True)
    figures()
    print_pdf()
    print("docs/report.pdf")
