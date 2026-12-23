# Final-deliverables validation

The November authoring/pitch-alignment record below is preserved. The latest
December 2 integration checks are appended at the end; `validation_results.json`
records the current document-export check snapshot.

Validated November 17, 2026 in an isolated worktree based on main's merge commit
`eef070620a6621a601287334345fa683a6b61194`. PR #2 was merged with a merge commit
guarded by expected head `c3c62b056f553c6e687a8299296c969fafa23f77`; both parents
and Keefer's original ancestry were verified. No branch was deleted.

## Scope and actual checks

This record covers documentation, content binding, export structure, timing and
visual review. The historical [PR #2 validation](../paired_inference.md#offline-reproduction-and-validation)
records 215 passing numerical tests at the validated analysis head. Its three
analysis/test file hashes and paired-result JSON hash matched the published
record before merging. There were no new PR reviews, comments, checks or blockers.
The numerical/model/statistical suite was **not repeated** for this delivery:
all numerical code and original results remain byte-identical to updated main.

The authoring review covered the archival report, professor update, integrated
methods/results, original figures and the local five-page progress PDF. The local
PDF's older test count, different uncertainty convention and local-only command
were not adopted. That draft and all unrelated local work remain preserved.

The separate export environment used **Python 3.9.6**, python-pptx **1.0.2**,
ReportLab **4.2.5**, PyMuPDF **1.26.5**, Markdown **3.9** and embedded Arial
regular/bold fonts. Package versions and font hashes are recorded in `build_manifest.json`.
The pitch-alignment rebuild (prior work, study period, percent improvement, manual-review
status, literature references) used Python 3.12.5 with the same pinned packages and font hashes.
The existing numerical environment was not altered. Initial export attempts
identified an incompatible ReportLab 5.1.0 release and layout/glyph issues;
the pinned compatible version, adjusted boxes and supported equation notation
resolved them. Staged review also caught intentional Markdown hard-break
spaces and an ASCII-header PDF treated as text; explicit line breaks and binary
attributes scoped to this bundle resolved the diff-check failures.
Failed/intermediate exports and previews remain outside the repo.

Actual successful commands from the repository root, using the separate export
interpreter and new output paths:

```sh
python scripts/build_final_deliverables.py --out /tmp/music-final-export-FRESH
python scripts/check_final_deliverables.py --output /tmp/music-final-check-FRESH.json
git diff --check
git diff --cached --check
```

`validation_results.json` records the final machine-readable result:

- **73 grouped content/export checks passed**, with no remaining failure.
- Report: **7 PDF pages**; deck: **16 PDF/PPTX slides**, comprising **11 main + 5 appendix**.
- **294 native editable text boxes**, native vector charts/shapes, embedded notes
  on every slide, and no out-of-page PPTX shapes.
- **790 PDF text spans** within page bounds; report contains **59 PDF links**.
- Reported Brier, ROC-AUC, AP, prevalence and all block/HAC tables match bundled
  outputs at the displayed precision. Benchmarks, coverage counts, first-origin
  timing example, economic-table bounds and song counts were cross-checked.
- Source/evidence hashes match; both report images are generated from the same
  saved-results-bound presentation geometry.
- **203 local file links and 28 Markdown anchors passed** with zero failures.
  External URLs were not exhaustively probed.
- Working and staged diff whitespace checks passed. Of 117 pre-existing main
  files, **115 are byte-identical**; only README navigation and the implementation
  handoff's current-stage banner change. Models, predictions, configuration,
  historical manifests, NLP code and historical validation records are untouched.

## Visual review

Every final rendered slide and report page was inspected after the glyph/layout
corrections. No clipping, collisions, missing glyphs or unreadable figure labels
remain in the reviewed PDFs.

| Pages/slides | Visual review result |
|---|---|
| Main 1–4 | Question, data funnel, coverage bars and numbered pipeline fit; chart labels and flow direction are readable. |
| Main 5–6 | Model equations render without missing glyphs; predictor month, assumed issuance and single-month target remain distinct. Timeline is marked schematic. |
| Main 7–9 | Same-date benchmark labels and Brier direction are explicit; nested samples and AP names are legible; zero-crossing intervals and all primary HAC settings are visible. |
| Main 10–11 | Measurement, episode, timing and provenance limits fit; conclusion preserves the qualified negative finding. |
| Appendix A–E | Sensitivity tables, diagnostics, reproduction levels, CRISP-DM decisions, references and TA clarification fit without clipping. |
| Report 1–7 | Section breaks, full tables, two figures, equations, references and reproduction commands are legible; no unintended overflow page or split table. |

The deck PDF uses ReportLab's shared vector geometry and explicit wrapping,
not a PowerPoint/Keynote rendering engine. Native-app font substitution or room
projection remains a presentation-machine check. PDF exports are available;
there is no missing report/deck export. Visual review of the shared-layout PDF
does not claim a native PowerPoint rendering test.

## Timing and remaining requirements

Main-slide targets are **40 / 55 / 60 / 65 / 65 / 70 / 70 / 60 / 75 / 55 / 45
seconds**, totaling **660 seconds (11:00)**. The main narration contains **1,258
words**, about 114 words/minute at that pace, including the planned chart-reading
pauses. This is a prepared timing plan, not a measured team rehearsal. Appendix
slides have no scheduled narration. The supplied 12:30 slot leaves 1:30 buffer;
whether Q&A is included remains unconfirmed.

Still to confirm: official date/time and Q&A allocation, submission deadline and
upload destination, report/deck format or length rules, final speakers and team
availability, presentation-machine behavior, and the TA's intended spread
interpretation. No email was sent. No new experiment or inference was performed.

## December 2, 2026 — review corrections and integration

PR #5 was merged into main as `587a6ceb6333f1afd6fce2888668ad34934af298`,
guarded by head `374f9deb1586337bf353d9a8e09fb30af5a01308`. Updated main
was merged into the pitch-alignment branch without conflicts. README preserves
both final-delivery navigation and the yield-spread follow-up. This prepares PR
#6 for its existing target, PR #3's branch; PR #3 is not merged by this step.

The report now separates corpus coverage (1973–2023, which includes 1973–75)
from training/eligibility exclusions that delay paired forecasts until November
1993. Prior-work wording acknowledges lagged associations without overstating
novelty. The report and team handoff link the completed, separately labeled
629-month spread-change supplement; they retain the original 183-month music
experiment and the unconfirmed TA interpretation. The report is dated December
2. Prepared narration remains 11:00 / 1,258 words, with no main-slide changes.

Validation on the assembled tree:

- Full integrated offline numerical suite: **228 passed in 10.19 seconds**,
  **0 failures/errors/skips**, under Python 3.9.6. This includes the fresh
  supplementary comparison performed by its reproduction test. The original
  and supplementary model/statistical code, predictions and manifests are
  byte-identical to main; no new experiment or NLP inference was run.
- All **11 supplementary input/code/output hashes** match. Main has 130 files;
  only README navigation and the earlier handoff banner differ among those
  existing files. All protected original experiment assets are preserved.
- Document checks: **73 grouped checks passed**, **213 local links and 28
  Markdown anchors**, with no failures; external URLs were not exhaustively
  probed. There are **7 report pages**, **16 PDF/PPTX slides**, **60 report
  links**, **795 in-bounds PDF text spans** and **294 editable text boxes**.
- Rebuilt report PDF, deck PDF/PPTX and build manifest using the separate pinned
  export environment (Python 3.9.6; package versions/font hashes in the manifest).
  Both report figures and speaker notes are unchanged. Reviewed report pages
  1, 2, 6 and 7 plus appendix A5 visually: corrected wording and new follow-up
  fit without clipping. Other report/deck pages retain their reviewed content.
- The document checker does not run pytest; its status text now makes that
  distinction explicit. The full numerical run above is separate evidence.
- Working and staged diff whitespace checks passed. Scoped changes and original
  workspace preservation were checked before publication. Nathan's and Keefer's
  original commits/authorship remain in ancestry; no force push or branch deletion.

The earlier limitations still apply: the PDF deck is a shared-vector-layout
export rather than a native PowerPoint roundtrip; font/projection behavior and
actual team timing need rehearsal. Q&A and official submission details remain
unconfirmed. The inaccessible Musthyala/IEEE citation title is still unverified,
and no manual lyric-emotion review is claimed. No email was sent.

## December 18, 2026 report rewrite

The report was rewritten to match the final 20 slide presentation. It now covers the error analysis (1999 false alarm, 2001 miss, 2023–24), the featured artist cause of the coverage drop, the lessons from the null result, the ranked next steps and the spread check. Exact tables moved to Appendix A, and the timeline figure (original Figure 6 without its title line) was added as `figures/probability_timeline.png`. The build script now copies that figure into the export.

- Numerical run on main at `e8f5942` (Python 3.9.6): **228 passed**. `verify_saved_results.py` output matches `docs/results/closeout_verification.json` apart from the script hash field, and `run_paired_inference.py` output is byte identical to `docs/results/paired_inference.json`.
- Document checker: **74 grouped checks passed**, 191 local links and 25 Markdown anchors with no failures. The report PDF has **8 pages** and **32 links**. The checker now expects 8 pages and confirms every report section heading appears in the PDF, in place of the old one section per page rule.
- Only `report.pdf` and `build_manifest.json` were taken from the fresh export. The deck PDF, speaker notes and both earlier figures rebuilt byte identical. The committed `presentation.pptx` was left as is.
- All report pages were reviewed visually after the rebuild.

## December 18, 2026 submission package

The report became the detailed project report, with new sections on approaches that did not work and team contributions, and the Model A backtest result. The IEEE paper (`paper/team5_ieee_paper.tex`), `SUBMISSION_README.md`, `DATA_README.md` and `scripts/package_deliverables.py` were added. The timeline figure was recropped at full resolution so the top axis and legend are intact.

- Document checker: passed, with the report PDF at 9 pages. The IEEE paper compiles with latexmk and pdflatex to 4 pages with no warnings.
- README steps 1 to 7 were run as written in a fresh Python 3.9.6 environment on a copy of the packaged source folder: 228 tests passed, the economic table rebuilt byte identical, the Model A backtest gave Brier 0.094921, the paired inference output was byte identical, ten figures rebuilt and the spread check gave 0.094374 and 0.092382.

## December 21, 2026 review fixes (PR #7)

Changes made in response to Kiran's review of `3a8a138`:

- Report Section 2 and paper Section III no longer say the 2,309 shortened credit songs failed for that reason alone. They are described as needing recording review, most with no other flag, and the coverage gain from admitting them is stated as hypothetical. The archive's flag table (`COMPLETE_RESEARCH_REPORT.md` §4.6) shows at least 19 of them also carry a version flag. The exact 2,237 / 72 split comes from a screening file that is not in the repository, so it is not quoted.
- Overfitting and changing coverage are presented as possible explanations. The text now separates the 46 to 61 training recession months from the three recessions in the evaluation window. The 2023–24 gain is the largest, not the only, period where Model B had lower loss: by target year, B also had lower mean loss in 2000 (−0.011) and 2007 (−0.051), recomputed from the saved primary predictions. The conclusion is stated as no observed benefit, with the 6 month interval excluding zero and the 12 and 24 month intervals including it.
- `SUBMISSION_README.md` now separates Part A (checking saved results) from Part B (rerunning lyric scoring), lists the private and external inputs, and runs `music_preparation` before `audit_osf_evidence.py --mapping`. `DATA_README.md` gives the Billboard archive range (August 4, 1958 to October 10, 2026) separately from the music sample (1973 to 2023).
- `scripts/package_deliverables.py` copies only `git ls-files --cached` paths for both code and data, refuses an output folder inside the repository, and requires an existing slides PDF. Tested with planted untracked files, which were excluded, and the packaged code folder matched the tracked file list exactly.
- Rebuilt: report PDF (9 pages), paper PDF (4 pages, no LaTeX warnings), build manifest and `validation_results.json` (checker passed, 75 groups). 228 tests passed.
