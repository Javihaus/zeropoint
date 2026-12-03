# Plots

The two charts of the README, drawn with [seaborn](https://seaborn.pydata.org/) from a table of numbers. Anyone can
draw them again and get the same files, to the last byte.

| Chart | What it shows |
|---|---|
| ![Right decision against time per decision](figures/accuracy-chart.png) | **Right decision.** How often each system picks the right option, or says none when none is right, against how long it takes. |
| ![Silent mistakes against time per decision](figures/silent-mistakes-chart.png) | **Silent mistakes.** How often each system picks an option with at least 90% confidence when none is right, against how long it takes. |

Colour is the system and marker shape is where it ran: circle on a 2-core CPU, square on a GPU, diamond through a hosted
API. ZeroPoint is the orange one.

## Open it in the browser

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Javihaus/zeropoint?devcontainer_path=.devcontainer/plots/devcontainer.json&quickstart=1)

This opens a Codespace with Python 3.13 and every package installed at the right version, and the notebook
[`code/plots.ipynb`](code/plots.ipynb) ready. Choose **Run All**: the notebook draws both charts and ends with a check
that they are the same files as the ones in the repository.

## Draw them again on your machine

Python 3.13 on Linux x86-64 gives identical files. From the root of the repository:

```bash
python -m venv .venv-plots && source .venv-plots/bin/activate
pip install -r Plots/requirements.txt

python Plots/code/extract_data.py    # summary.json -> Plots/data/benchmark_points.csv
python Plots/code/make_figures.py    # the CSV -> Plots/figures/*.png
python Plots/code/verify.py          # checks every step against the files in the repository
```

`verify.py` ends with `ALL CHECKS PASSED` when the table is what the benchmark gave, and the two charts, drawn again
from the table, are the same files as the ones in `figures/`.

To draw the charts from the table alone, without the benchmark, skip the first command: the table is in the
repository.

To use the notebook outside Codespaces, install `Plots/requirements-notebook.txt` instead of `requirements.txt`, and
open `Plots/code/plots.ipynb` in Jupyter or VS Code.

## What is in the folder

```
Plots/
├── requirements.txt           every package at an exact version, the indirect ones too
├── requirements-notebook.txt  the same, plus what the notebook needs
├── data/
│   ├── benchmark_points.csv   one row per point of the charts: system, hardware, median time, right decision, silent mistakes
│   └── source.json            which summary.json the table was made from (sha256)
├── code/
│   ├── plots.ipynb            the three steps in a notebook
│   ├── extract_data.py        step 1: summary.json -> the table
│   ├── make_figures.py        step 2: the table -> the two charts
│   └── verify.py              step 3: draws everything again and compares
└── figures/
    ├── accuracy-chart.png
    ├── silent-mistakes-chart.png
    └── SHA256SUMS
```

The Codespace is set up by `.devcontainer/plots/devcontainer.json`.

## Why the result is the same every time

- **One input.** Every number on a chart is a row of `data/benchmark_points.csv`. Nothing is typed into the drawing
  code, and the table is made from `benchmarks/compare/results/summary.json` by `extract_data.py`.
- **Nothing is random.** The charts have no sampling, no jitter and no random seed to set. The position of every label
  is written in `make_figures.py`.
- **Fixed rounding and row order** in the table, and `\n` line endings, so the CSV is identical on every machine.
- **Fixed versions.** `requirements.txt` pins every package. Matplotlib draws text and shapes with its own copy of
  FreeType and its own font (DejaVu Sans), so the same version gives the same pixels, with no font to install.
- **No version stamp in the PNG.** The file holds the picture only, so it does not change when the drawing code does not.

On another operating system the table is still identical, but a PNG can differ by a few anti-aliased pixels. In that
case `verify.py` says how many pixels differ, so a rendering detail can be told from a different chart.

## Change a chart

Edit `make_figures.py`, then run `python Plots/code/verify.py --update` to write the new files and their checksums, and
`python Plots/code/make_figures.py --publish-assets` to copy the charts to `assets/`, where the README reads them.

If `benchmarks/compare/results/summary.json` changes (a new benchmark run), run `extract_data.py` again first. A new
system needs a row in the `POINTS` list of `extract_data.py`, a colour in `SYSTEMS` and an entry in `LABELS` of
`make_figures.py`.
