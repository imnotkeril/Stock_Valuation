# ADR-010: python-pptx for PowerPoint reports

- Status: accepted
- Date: 2026-12-22

## Context and problem
SPEC F30 asks for reports as PowerPoint slides next to PDF, Excel, CSV, JSON and HTML.

## Considered options
1. python-pptx (MIT): writes real .pptx files, no Office needed
2. export HTML or PDF pages as pictures inside slides
3. no PowerPoint

## Decision
Option 1. `utils/report_pptx.py` renders the same `Report` model as the other formats; tables stay editable, charts are the PNG pictures of the PDF. The import is optional: without the package the format is not offered.

## Consequences
- Good: one report model, all formats; the only new package is python-pptx (its dependencies lxml, Pillow, XlsxWriter and typing-extensions were already installed).
- Bad: charts in slides are pictures; the last release is from 2024, so a future Python version may need a replacement.
