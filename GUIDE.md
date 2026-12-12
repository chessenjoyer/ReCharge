# Running ReCharge

[Results](README.md) · [File map](PYTHON_FILES.md) · [Evaluation design](REVIEW_CORE_ONLINE.md) · [Checks and limits](REPOSITORY_REVIEW.md)

## 1. Check the main result without a GPU

Use Python 3.12 and run from the root of the English branch. An isolated environment keeps the pinned packages separate.

```bash
git clone --branch codex/english --single-branch https://github.com/chessenjoyer/ReCharge.git
cd ReCharge
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m pip install -c constraints-replay.txt numpy pandas
python paper/intervals.py --check
python paper/ablation.py .
```

Expect 24 checked rows and validation weights of 0.72 and 0.28. The [paper guide](paper/README.md) explains the aggregation. These calculations reuse saved outputs.

## 2. Verify the five-seed benchmark

```bash
python -m pip install -c constraints-replay.txt -e ".[test,ncm,report]" python-calamine==0.5.4
python -m experiments.benchmark26.score --check
python -m experiments.cs2_benchmark.compare
python -m pytest -q
```

The XJTU script checks forecasts and scores. The CS2 command validates stored fit digests and aggregates cell scores. To recompute CS2 errors against the discharge labels, first run `python -m experiments.cs2_benchmark.prepare` to download and verify the source archives. Then run `python -m experiments.cs2_benchmark.compare --data runs/cs2_data`.

## 3. Refit the two ensembles

Follow [XJTU](paper/seeds_xjtu/README.md) using the [Wang data release](https://doi.org/10.5281/zenodo.10963339), then [CS2](paper/seeds_cs2/README.md) using the [CALCE data](https://calce.umd.edu/battery-data). Refit scripts need the original inputs and compatible hardware. See the [complete XJTU](experiments/benchmark26/README.md) and [CS2](experiments/cs2_benchmark/README.md) candidate lists for separate retraining commands.

## 4. Explore earlier studies

[Notebooks](Notebooks/README.md) · [Published comparisons](BENCHMARKS.md) · [Data sources](Data/README.md) · [Processed tables](processed_results/README.md)

`python -m recharge check` checks earlier releases and stored tables. `python -m recharge reproduce` rebuilds the earlier protocol summaries. Both have a different scope from the ten-seed comparison. Optional dependencies and upstream artifacts for individual notebooks are listed in their guides.
