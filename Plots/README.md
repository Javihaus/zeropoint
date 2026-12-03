# Plots

The two charts of the README, drawn with [seaborn](https://seaborn.pydata.org/). All the code is in one notebook,
[`code/plots.ipynb`](code/plots.ipynb). Choose **Run All** and the charts are drawn again.

| Chart | What it shows |
|---|---|
| ![Right decision against time per decision](figures/accuracy-chart.png) | **Right decision.** How often each system picks the right option, or says none when none is right, against how long it takes. |
| ![Silent mistakes against time per decision](figures/silent-mistakes-chart.png) | **Silent mistakes.** How often each system picks an option with at least 90% confidence when none is right, against how long it takes. |

Colour is the system and marker shape is where it ran: circle on a 2-core CPU, square on a GPU, diamond through a hosted
API. ZeroPoint is the orange one.

## Open it in the browser

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Javihaus/zeropoint?devcontainer_path=.devcontainer/plots/devcontainer.json&quickstart=1)

This opens a Codespace with Python 3.13, every package installed at the right version, and the notebook ready.

## Open it on your machine

```bash
pip install -r Plots/requirements.txt
```

Then open `Plots/code/plots.ipynb` in Jupyter or VS Code and choose **Run All**. Python 3.13 and the versions of
`requirements.txt` give the same files, pixel by pixel, on Linux x86-64. Nothing in the notebook is random.

## Where the data comes from

One file of this repository: `benchmarks/compare/results/summary.json`, written by the benchmark run
(`benchmarks/compare/report.py`). The notebook reads it and makes a table with one row per point of the charts,
`data/benchmark_points.csv`. If you open the notebook alone, outside the repository, it downloads `summary.json` from
GitHub.

## What is in the folder

```
Plots/
├── requirements.txt          every package at an exact version, the indirect ones too
├── code/plots.ipynb          the data, the table and the two charts: all the code
├── data/benchmark_points.csv the table the charts are drawn from, one row per point
└── figures/                  the two charts the notebook draws
```

## Change a chart

Edit the notebook and run it. To use the new charts in the README, set `PUBLISH = True` in its last cell: it copies
them to `assets/`, where the README reads them.

A new system in the benchmark needs a row in the `POINTS` list of the notebook, a colour in `SYSTEMS` and an entry in
`LABELS`.
