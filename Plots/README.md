# Plots

The two charts of the README, drawn with [seaborn](https://seaborn.pydata.org/) from a table of numbers. Anyone can
draw them again and get the same files, to the last byte.

| Chart | What it shows |
|---|---|
| ![Right decision against time per decision](figures/accuracy-chart.png) | **Right decision.** How often each system picks the right option, or says none when none is right, against how long it takes. |
| ![Silent mistakes against time per decision](figures/silent-mistakes-chart.png) | **Silent mistakes.** How often each system picks an option with at least 90% confidence when none is right, against how long it takes. |

Marker shape tells where a system ran: circle on a 2-core CPU, square on a GPU, diamond through a hosted API. ZeroPoint
is the orange one.

## Draw them again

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

To draw the charts from the table alone, without the benchmark, skip the second command: the table is in the
repository.

## What is in the folder

```
Plots/
├── requirements.txt          every package at an exact version, the indirect ones too
├── data/
│   ├── benchmark_points.csv  one row per point of the charts: system, hardware, median time, right decision, silent mistakes
│   └── source.json           which summary.json the table was made from (sha256)
├── code/
│   ├── extract_data.py       step 1: summary.json -> the table
│   ├── make_figures.py       step 2: the table -> the two charts
│   └── verify.py             draws everything again and compares
└── figures/
    ├── accuracy-chart.png
    ├── silent-mistakes-chart.png
    └── SHA256SUMS
```

## Why the result is the same every time

- **One input.** Every number on a chart is a row of `data/benchmark_points.csv`. Nothing is typed into the drawing
  code, and the table is made from `benchmarks/compare/results/summary.json` by `extract_data.py`.
- **Nothing is random.** The charts have no sampling, no jitter and no random seed to set. The position of every label
  is written in `make_figures.py`.
- **Fixed rounding and row order** in the table, and `\n` line endings, so the CSV is identical on every machine.
- **Fixed versions.** `requirements.txt` pins every package. Matplotlib draws text and shapes with its own copy of
  FreeType, so the same version gives the same pixels.
- **Fixed fonts.** Jost and IBM Plex Mono come from `assets/brand/fonts`. If they are missing the script stops, instead
  of drawing with another font.
- **No version stamp in the PNG.** The file holds the picture only, so it does not change when the drawing code does not.

On another operating system the table is still identical, but a PNG can differ by a few anti-aliased pixels. In that
case `verify.py` says how many pixels differ, so a rendering detail can be told from a different chart.

## Change a chart

Edit `make_figures.py`, then run `python Plots/code/verify.py --update` to write the new files and their checksums, and
`python Plots/code/make_figures.py --publish-assets` to copy the charts to `assets/`, where the README reads them.

If `benchmarks/compare/results/summary.json` changes (a new benchmark run), run `extract_data.py` again first. A new
system needs a row in the `POINTS` list of `extract_data.py` and an entry in `LABELS` of `make_figures.py`.
