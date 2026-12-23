"""Assemble the final submission folder: report (Word and PDF), IEEE paper, data,
source code, presentation and README.

Needs pandoc and latexmk on PATH. Run from the repository root:

    python scripts/package_deliverables.py --out ../Team5_Final_Deliverables \
        --presentation "path/to/Team 5 - Final Presentation.pdf"

Only files tracked by git are copied into the code and data folders. The output
folder must be outside the repository. The report PDF is taken as committed in docs/final/report.pdf; rebuild it first with
scripts/build_final_deliverables.py if report.md changed.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "docs" / "final"
GITHUB = "https://github.com/kirankigi5/music_as_recession_alternate_data/blob/main/"

DATA = {
    "raw": ["billboard_hot100_all.csv", "fredgraph.csv", "GS10.csv"],
    "processed": ["data/processed/economic_monthly.csv", "docs/data_manifest.json"],
    "derived/music_experiment": ["docs/results/paired_inference.json",
                                 "docs/results/closeout_verification.json"],
    "derived/music_experiment/primary_cov70": ["docs/results/exploratory_primary_cov70"],
    "derived/music_experiment/sensitivity_cov75": ["docs/results/exploratory_sensitivity_cov75"],
    "derived/music_experiment/sensitivity_cov80": ["docs/results/exploratory_sensitivity_cov80"],
    "derived/baseline_backtest": ["reports/baseline_backtest"],
    "derived/spread_change": ["docs/results/supplementary_spread_change"],
    "lyrics_matching": ["reports/missing_song_links_1973_2023.csv"],
    "lyrics_matching/config": ["config"],
}

TABLE_BORDERS = ('<w:tblBorders>' + ''.join(
    '<w:%s w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>' % side
    for side in ("top", "left", "bottom", "right", "insideH", "insideV")) + '</w:tblBorders>')


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def reference_docx(path):
    """Pandoc's default Word template with bordered tables and a shaded header row."""
    default = subprocess.check_output(["pandoc", "--print-default-data-file", "reference.docx"])
    path.write_bytes(default)
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    styles = files["word/styles.xml"].decode()
    table = re.search(r'<w:style w:type="table"[^>]*w:styleId="Table".*?</w:style>', styles, re.S).group(0)
    fixed = table.replace('<w:tblInd w:w="0" w:type="dxa" />',
                          '<w:tblInd w:w="0" w:type="dxa" />' + TABLE_BORDERS, 1)
    fixed = fixed.replace('<w:vAlign w:val="bottom"/>',
                          '<w:shd w:val="clear" w:color="auto" w:fill="E8EEF4"/><w:vAlign w:val="bottom"/>', 1)
    assert fixed != table
    files["word/styles.xml"] = styles.replace(table, fixed).encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)


def report_docx(out, work):
    text = (FINAL / "report.md").read_text()
    title, text = text.split("\n", 1)
    assert title.startswith("# ")
    text = text.replace("<br />\n", "\\\n")
    text = text.replace('<div class="page-break"></div>',
                        '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```')

    def absolute(match):
        label, target = match.group(1), match.group(2)
        if re.match(r"^[a-z]+:", target) or target.startswith("figures/"):
            return match.group(0)
        part, sep, anchor = target.partition("#")
        path = (FINAL / part).resolve().relative_to(ROOT).as_posix()
        return "[%s](%s%s%s%s)" % (label, GITHUB, path, sep, anchor)

    text = re.sub(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)", absolute, text)
    source = work / "report.md"
    source.write_text(text)
    reference = work / "reference.docx"
    reference_docx(reference)
    subprocess.run(["pandoc", str(source), "-o", str(out), "--reference-doc", str(reference),
                    "--resource-path", str(FINAL),
                    "--metadata", "title=" + title[2:]], check=True)


def paper(out_dir, work):
    build = work / "paper"
    shutil.copytree(FINAL / "paper", build, ignore=shutil.ignore_patterns("*.pdf", "*.aux", "*.log",
                                                                         "*.out", "*.fls", "*.fdb_latexmk"))
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                    "team5_ieee_paper.tex"], cwd=build, check=True, stdout=subprocess.DEVNULL)
    copy(build / "team5_ieee_paper.pdf", out_dir / "Team5_Research_Paper_IEEE.pdf")
    copy(FINAL / "paper" / "team5_ieee_paper.tex", out_dir / "latex_source" / "team5_ieee_paper.tex")
    copy(FINAL / "paper" / "figures", out_dir / "latex_source" / "figures")


def tracked(prefix=""):
    """Tracked paths only, so private untracked or ignored files never leave the repository."""
    args = ["git", "ls-files", "--cached", "-z"] + ([prefix] if prefix else [])
    names = subprocess.check_output(args, cwd=ROOT).decode().split("\0")
    return [name for name in names if name and (ROOT / name).is_file()]


def source_code(dst):
    for name in tracked():
        copy(ROOT / name, dst / name)


def data(dst):
    for folder, sources in DATA.items():
        for source in sources:
            names = tracked(source)
            if not names:
                raise SystemExit("not tracked by git: " + source)
            for name in names:
                if name == source:
                    copy(ROOT / name, dst / folder / Path(name).name)
                else:
                    copy(ROOT / name, dst / folder / Path(name).relative_to(source))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="new folder; an existing one is refused")
    parser.add_argument("--presentation", type=Path, required=True, help="final slides PDF to include")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists():
        parser.error("--out must not exist")
    if out == ROOT or ROOT in out.parents:
        parser.error("--out must be outside the repository")
    if args.presentation.suffix.lower() != ".pdf" or not args.presentation.is_file():
        parser.error("--presentation must be an existing PDF file")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        report_dir = out / "1_Detailed_Project_Report"
        copy(FINAL / "report.pdf", report_dir / "Team5_Detailed_Project_Report.pdf")
        report_docx(report_dir / "Team5_Detailed_Project_Report.docx", work)
        paper(out / "2_Short_Research_Paper", work)
    data(out / "3_Data")
    copy(FINAL / "DATA_README.md", out / "3_Data" / "README.md")
    source_code(out / "4_Source_Code" / "music_as_recession_alternate_data")
    copy(args.presentation, out / "5_Presentation" / "Team5_Final_Presentation.pdf")
    copy(FINAL / "SUBMISSION_README.md", out / "README.md")
    print("Wrote", out)


if __name__ == "__main__":
    main()
