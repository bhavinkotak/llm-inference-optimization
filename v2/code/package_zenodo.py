"""Builds zenodo/metadata.json, copies the PDF, and zips the reproducibility package.

Usage: python code/package_zenodo.py   (after compiling paper/main.pdf)
"""

from __future__ import annotations

import html
import json
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZEN = ROOT / "zenodo"
SLUG = "llm-inference-optimization"
EXCLUDE_DIRS = {".venv", "__pycache__", ".pytest_cache", "zenodo"}
EXCLUDE_SUFFIX = {".aux", ".log", ".out", ".blg", ".bbl", ".toc", ".synctex.gz", ".fls", ".fdb_latexmk"}
CHANGES = [
    "Withdrew every deployment and cost number from version 1.0, along with its GPU utilization figures. None of them had supporting data.",
    "A discrete-event simulator of one serving node replaces them. Its roofline cost model and memory model are written out in full.",
    "One hypothesis was pre-registered with a decision rule, and the verdict is computed from the results.",
    "Each policy follows written rules for invalid inputs, out-of-memory, preemption, and queue timeouts.",
    "Results now carry five-seed confidence intervals. The paper adds an ablation over six policies and a sensitivity analysis of the cost model.",
    "Fixed the BucketServe reference (arXiv:2507.17120) and swapped blog citations for verifiable records.",
    "The title now says what the evidence is: a simulation, with no production measurement.",
]


ACCENTS = {r"{\'I}": "\u00cd", r"{\~n}": "\u00f1", r"{\'e}": "\u00e9", r"{\'o}": "\u00f3", r"{\L}": "\u0141",
           "$_2$": "2"}


def latex_to_text(s: str) -> str:
    for k, v in ACCENTS.items():
        s = s.replace(k, v)
    s = re.sub(r"\\%", "%", s)
    s = re.sub(r"\\emph\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\{([^{}]*)\}", r"\1", s)
    s = s.replace("~", " ").replace("{", "").replace("}", "")
    return " ".join(s.split())


def bib_entries(text: str) -> list[dict[str, str]]:
    out = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", text, re.DOTALL):
        fields = {k.lower(): v.strip() for k, v in
                  re.findall(r"(\w+)\s*=\s*\{(.*?)\}\s*,?\s*\n", m.group(3) + "\n", re.DOTALL)}
        out.append(fields)
    return out


def format_ref(e: dict[str, str]) -> str:
    authors = [a.strip() for a in e["author"].split(" and ")]
    names = []
    for a in authors:
        if a == "others":
            names.append("et al.")
            continue
        last, _, first = a.partition(",")
        names.append(latex_to_text(f"{first.strip()} {last.strip()}".strip()))
    venue = re.sub(r",?\s*arXiv:\S+", "", e.get("booktitle") or e.get("journal", ""))
    ids = []
    if m := re.search(r"DOI (10\.\S+)", e.get("note", "")):
        ids.append(f"doi:{m.group(1)}")
    if e.get("doi"):
        ids.append(f"doi:{e['doi']}")
    if e.get("eprint"):
        ids += [f"arXiv:{e['eprint']}", f"doi:10.48550/arXiv.{e['eprint']}"]
    authors_txt = ", ".join(names).replace(", et al.", " et al")
    return f"{authors_txt}. {latex_to_text(e['title'])}. {latex_to_text(venue)}, {e['year']}. {', '.join(ids)}"


def main() -> None:
    tex = (ROOT / "paper" / "main.tex").read_text()
    title = latex_to_text(re.search(r"\\title\{(.*?)\}\n", tex, re.DOTALL).group(1))
    abstract = latex_to_text(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL).group(1))
    keywords = [k.strip() for k in
                re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, re.DOTALL).group(1).split(",")]
    refs = [format_ref(e) for e in bib_entries((ROOT / "paper" / "references.bib").read_text())]
    desc = (f"<p>{html.escape(abstract)}</p><p><strong>Changes in version 2.0</strong></p><ul>"
            + "".join(f"<li>{html.escape(c)}</li>" for c in CHANGES) + "</ul>"
            + "<p><em>All quantitative results come from a simulation. None of them are hardware measurements.</em></p>")
    meta = {
        "title": title,
        "upload_type": "publication",
        "publication_type": "preprint",
        "description": desc,
        "creators": [{"name": "Kotak, Bhavin", "affiliation": "IBM, Armonk, NY", "orcid": "0009-0006-4793-7046"}],
        "keywords": keywords,
        "license": "cc-by-4.0",
        "access_right": "open",
        "version": "2.0",
        "language": "eng",
        "references": refs,
        "notes": ("Reproduce all results, figures, and tables: unzip the code-data archive, install Python 3.12 "
                  "with numpy, scipy, pandas, matplotlib, and pytest, then run `python code/run_all.py` from the "
                  "archive root (about 2.5 minutes of wall-clock time with six worker processes on a laptop CPU). Run `python -m pytest tests` for the unit tests. "
                  "Rebuild the PDF with pdflatex and bibtex in paper/."),
        "related_identifiers": [{"identifier": f"https://github.com/bhavinkotak/{SLUG}",
                                 "relation": "references", "resource_type": "software", "scheme": "url"}],
    }
    ZEN.mkdir(exist_ok=True)
    (ZEN / "metadata.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    shutil.copyfile(ROOT / "paper" / "main.pdf", ZEN / f"{SLUG}-v2.pdf")

    zpath = ZEN / f"{SLUG}-v2-code-data.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_dir() or set(rel.parts) & EXCLUDE_DIRS:
                continue
            if any(p.name.endswith(s) for s in EXCLUDE_SUFFIX) or p.name.startswith("."):
                continue
            z.write(p, f"{SLUG}-v2/{rel}")
    print(zpath, zpath.stat().st_size)


if __name__ == "__main__":
    main()
