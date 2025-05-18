"""Build README.md from paper/paper.tex, paper/numbers.tex and paper/robustness_table.tex.

The README is the paper text in Markdown. Handles only the small LaTeX subset
used in paper.tex.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BS = "\\"  # one backslash, to keep the LaTeX patterns below readable

HEADER = """# Trader Behavior and Market Dynamics in the 2024 U.S. Election Prediction Markets: An Analysis of Small- and Large-Trade Impact on Kalshi

**Author:** Baz Cosmopoulos
**Date:** May 9, 2025

> The paper is [`paper/paper.pdf`](paper/paper.pdf); this README is the paper text in Markdown.

## Reproducing the analysis

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt   # or: python -m venv .venv && pip install -r requirements.txt
python scripts/run_all.py        # downloads raw trades if missing, verifies checksums, runs all stages
python -m pytest                 # unit tests
cd paper && pdflatex paper.tex   # rebuild the PDF (run twice)
python scripts/make_readme.py    # regenerate this README from the paper
```

The raw trades (about 17 MB) are not committed. `pipeline/fetch_trades.py` downloads them from Kalshi's public trades endpoint, which needs no authentication, and `pipeline/verify_raw.py` checks them against the SHA-256 content hashes in that file. All numbers in the paper are generated from `results/*.json` by `scripts/s06_numbers.py`, except the four trade-size means and medians, which are written directly in the source and match `results/reproduction.json`.

| Path | Contents |
|---|---|
| `pipeline/` | download and checksum verification of the raw trade data |
| `pmstudy/` | analysis library: data, segmentation, regressions, events, Granger tests |
| `scripts/` | pipeline stages `s00`-`s07`, `run_all.py`, `make_readme.py`, `repro_env.py` |
| `results/` | machine-readable results (JSON) |
| `figures/` | figures for the paper |
| `paper/` | paper (LaTeX source, generated numbers and table, PDF) |
| `tests/` | unit tests |

---
"""


def table_md(tex):
    """Convert the generated robustness table to Markdown."""
    cap = re.search(r"\\caption\{(.*?)\}\n", tex, re.S).group(1)
    body = tex[tex.index(BS + "begin{tabular}"):tex.index(BS + "end{tabular}")]
    rows = [re.sub(r"\\hline|\\begin\{tabular\}\{[^}]*\}", "", r).strip() for r in body.split(BS + BS)]
    rows = [r for r in rows if "&" in r]

    def cells(r):
        out = []
        for c in r.split("&"):
            c = c.strip()
            m = re.match(r"\\multicolumn\{2\}\{c\}\{(.*)\}", c)
            out += [m.group(1), m.group(1)] if m else [c]
        return out
    head, thr, sub = cells(rows[0]), cells(rows[1]), cells(rows[2])
    hdr = [""] + [f"{head[k]}, {sub[k]} (large from {thr[k]})" for k in range(1, 9)]
    lines = ["| " + " | ".join(hdr) + " |", "|" + ":-:|" * 9]
    for r in rows[3:]:
        lines.append("| " + " | ".join(c.replace(BS + "quad ", "&nbsp;&nbsp;").replace("$<$", "<").replace("*", BS + "*") for c in cells(r)) + " |")
    return f"\nTable 1: *{cap}*\n\n" + "\n".join(lines) + "\n"


def main():
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (ROOT / "paper/numbers.tex").read_text("utf-8")))
    full = (ROOT / "paper/paper.tex").read_text("utf-8")
    bib = re.findall(r"\\bibitem\{(\w+)\} (.*)", full)
    num = {k: n + 1 for n, (k, _) in enumerate(bib)}
    t = full[full.index(BS + "section{"):full.index(BS + "begin{thebibliography}")]
    t = t.replace(BS + "input{robustness_table.tex}", table_md((ROOT / "paper/robustness_table.tex").read_text("utf-8")))
    for k in sorted(macros, key=len, reverse=True):
        t = re.sub(r"\\" + k + r"(?![A-Za-z])(\{\})?", lambda m, v=macros[k]: v.replace("$<$", "<"), t)
    t = re.sub(r"\\begin\{abstract\}\s*\\noindent\s*", "## Abstract\n", t).replace(BS + "end{abstract}", "")
    fig = {"fig1_dpgmm_sizes.png": "Figure 1", "fig3_impact.png": "Figure 2", "fig4_persistence.png": "Figure 3"}

    def figure(m):
        body = m.group(1)
        src = re.search(r"\\includegraphics\[[^\]]*\]\{\.\./(figures/[^}]+)\}", body).group(1)
        cap = re.search(r"\\caption\{(.*)\}\s*$", body.strip(), re.S).group(1)
        return f'\n<p align="center"><img src="./{src}" width="80%"></p>\n\n{fig[Path(src).name]}: {cap}\n'

    t = re.sub(r"\\begin\{figure\}\[h\](.*?)\\end\{figure\}", figure, t, flags=re.S)
    t = re.sub(r"\\begin\{enumerate\}\\itemsep 1pt", "", t).replace(BS + "end{enumerate}", "")
    t = re.sub(r"\n\\item ", "\n1. ", t)
    t = re.sub(r"\n(\(i+\)) ", r"\n- \1 ", t)
    out, s_, ss, sss = [], 0, 0, 0
    for line in t.splitlines():  # number sections like the PDF
        if line.startswith(BS + "section*{"):
            line = "## " + line[10:-1]
        elif line.startswith(BS + "section{"):
            s_, ss = s_ + 1, 0
            line = f"## {s_} {line[9:-1]}"
        elif line.startswith(BS + "subsection{"):
            ss, sss = ss + 1, 0
            line = f"### {s_}.{ss} {line[12:-1]}"
        elif line.startswith(BS + "subsubsection{"):
            sss += 1
            line = f"#### {s_}.{ss}.{sss} {line[15:-1]}"
        out.append(line)
    t = "\n".join(out)
    t = re.sub(r"\\href\{([^}]*)\}\{([^}]*)\}", r"[\2](\1)", t)
    t = re.sub(r"\\texttt\{(.*?)\}", lambda m: "`" + m.group(1).replace(BS + "_", "_") + "`", t)
    t = re.sub(r"\\textbf\{(.*?)\}", r"**\1**", t)
    t = re.sub(r"\\emph\{(.*?)\}", r"*\1*", t)
    t = re.sub(r"\s?\\cite\{([\w,]+)\}",
               lambda m: " [" + ", ".join(str(num[k]) for k in m.group(1).split(",")) + "](#references)", t)
    t = re.sub(r"Table~\\ref\{tab:robust\}", "Table 1", t)
    t = re.sub(r"(Section|Figures?)~", r"\1 ", t).replace("and~3", "and 3")
    for a, b in ((BS + "%", "%"), (BS + "_", "_"), ("---", "—"), ("--", "–"), (BS + "&", "&"), ("``", '"'),
                 ("''", '"'), (BS + " ", " "), ("{,}", ","), ("{}", "")):
        t = t.replace(a, b)
    t = re.sub(r"(?<![`\w])`([^`'\n]+)'", r"'\1'", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()

    def bibmd(x):
        x = re.sub(r"\\emph\{(.*?)\}", r"*\1*", x)
        x = re.sub(r"\\url\{(.*?)\}", r"<\1>", x)
        return x.replace(BS + "&", "&").replace("--", "–").replace(BS + '"u', "ü")
    refs = '\n\n<a id="references"></a>\n## References\n' + "".join(
        f"{n + 1}. {bibmd(x)}\n" for n, (_, x) in enumerate(bib))
    (ROOT / "README.md").write_text(HEADER + "\n" + t + refs, encoding="utf-8", newline="\n")
    left = re.findall(r"\\[A-Za-z]+", re.sub(r"\$[^$]*\$", "", t + refs))  # math is rendered by GitHub
    assert not left, sorted(set(left))
    print("README.md written")


if __name__ == "__main__":
    main()