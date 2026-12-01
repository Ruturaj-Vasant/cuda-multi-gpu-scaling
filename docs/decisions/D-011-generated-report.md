---
status: Accepted
date: 2026-11-21
areas: report
touches: report/, analysis/build_all.py, analysis/mn_analyze.py
supersedes: none
decision: "The report PDF is generated in Python from report/data.json, so every number in its text comes from the measurements."
---

# D-011: The report is generated from data.json

## Context

The report quotes many numbers from three machines, and they change with every re-run.
Numbers typed by hand drift away from the results.
The date is about 2026-11-21.

## Decision

- `analysis/build_all.py` writes `report/data.json` and the figures; `analysis/mn_analyze.py` writes `report/mn_data.json` and the multi-machine figures.
- `report/make_report.py` builds `report/report.pdf` with the reportlab helpers in `report/rl.py`, reused from Lab 3.
- Fixed text is in `report/text_static.py`; paragraphs with numbers are filled from the data in `report/results_text.py`.

## Not built

- A hand-written report in LaTeX or a word processor: not recorded as considered.

## Alternatives rejected

- **Typing numbers into the text.** They drift from the measurements after each re-run.

## Consequences

- A number in the report text is changed by changing the analysis or the data, never by editing the sentence.

## Verification

- `python3 report/make_report.py` prints `wrote .../report.pdf` when it succeeds.
