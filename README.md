# N-beats-deep-learning-for-demand-forecasting
Implementation of N-beats deep learning algorithm using darts to forecast multiple univariate time series forecasting algorithms.When compared with other univariate time series forecasting models in darts like Holts-Winter Exponential Smoothing Model, Single Exponential Smoothing Model, Double Exponential Smoothing Model, AutoARIMA, Moving Average this model performed better improving the accuracy by 13%.
# N-BEATS Demand Forecasting — Edeka (Week × Store × L4)

A Jupyter notebook implementing the **N-BEATS** (Neural Basis Expansion Analysis for Time Series) model for weekly retail demand forecasting. Originally adapted from a Hershey POC that ran on monthly statistical items, this version targets sample mocked up data from a POC project at o9 at the **Week × Store × L4 product hierarchy** level.

---

## Overview

The notebook trains an N-BEATS deep learning model using the [Darts](https://unit8co.github.io/darts/) library to forecast weekly sales across multiple store × product-category intersections. It supports backtesting against historical cutoff dates and outputs per-intersection forecasts alongside MAPE accuracy metrics.

---

## Requirements

| Package | Notes |
|---|---|
| `darts==0.34.0` | Core forecasting library (includes NBEATSModel, Scaler, etc.) |
| `pyyaml==5.4.1` | Required by Darts |
| `numpy` | Array operations |
| `pandas` | Data manipulation |
| `matplotlib==3.1.3` | Plotting (pinned for compatibility) |
| `torch` | PyTorch backend for N-BEATS |
| `pytorch-lightning` | Training loop used by Darts |

> **Note:** The notebook was developed on Google Colab with a GPU runtime. Training time is approximately 15 minutes per store for 50 epochs with a batch size of 1,000. 30 epochs was found sufficient in practice.

Install dependencies:

```bash
pip install darts pyyaml==5.4.1
pip install matplotlib==3.1.3  # Colab: replaces default matplotlib
```

---

## Input Data

The notebook expects a CSV file named **`Items_at_L4_level.csv`** in the working directory with the following columns:

| Column | Type | Description |
|---|---|---|
| `Location.[Location]` | `str` | Store identifier (e.g. `"200001"`) |
| `Item.[L4]` | `str` | Product hierarchy level 4 category (e.g. `"Softdrinks"`) |
| `Time.[Week]` | `datetime` | Week start date (parsed as weekly frequency, Mon-anchored) |
| `Actual Covid Corrected` | `float` | COVID-adjusted actual sales units |

A composite key (`key`) is created as `Location.[Location] + "_" + Item.[L4]`, representing each unique Store × L4 intersection.

---

## Workflow

### 1. Data Preparation

- Load the CSV and build the `key` column (store × L4).
- Scrub any negative actuals to zero.
- Set the **backtest cutoff date** — the notebook supports two preconfigured dates:
  - `2021-09-27` (Backtest 1)
  - `2022-01-03` (Backtest 2)
- Filter to **active and trainable series**: those with a start date before the backtest cutoff and an end date after it.

### 2. Series Preparation

For each store × L4 intersection:
- Require at least **52 weeks** of total history.
- Fill missing dates using Darts' `MissingValuesFiller`.
- Scale each series individually using Darts' `Scaler` (min-max normalization).
- Split into **train** (up to the backtest cutoff) and **validation** (next 14 weeks).
- Only include series where the training portion is ≥ 52 weeks.

All valid training series are collected into a list and passed to the model together (global training across intersections).

### 3. Model Configuration

The N-BEATS model is instantiated with the following hyperparameters:

```python
NBEATSModel(
    input_chunk_length  = 52,     # weeks of history used as input
    output_chunk_length = 14,     # weeks to forecast
    generic_architecture= True,
    num_stacks          = 10,
    num_blocks          = 1,
    num_layers          = 4,
    layer_widths        = 512,
    n_epochs            = 30,
    nr_epochs_val_period= 1,
    batch_size          = 1000,
    model_name          = "nbeats_run_train_val_backtest1_store1",
    force_reset         = True,   # start training from scratch
    save_checkpoints    = True,   # save intermediate model states
)
```

> `force_reset=True` clears any previously saved model state. Set to `False` to resume training from a checkpoint.

### 4. Training

```python
model_train.fit(series=train_list)
```

Training runs globally across all series in `train_list`. On a single store (`200001`) with ~30 epochs and batch size 1,000, this takes roughly **15 minutes** on a GPU runtime.

### 5. Evaluation & Results

After training, the model generates 14-week forecasts for each intersection. Results are evaluated using:

- **DARTS built-in MAPE** (`darts.metrics.mape`)
- **Custom MAPE** — a manually implemented version for cross-validation

Two output dataframes are produced:

| DataFrame | Contents |
|---|---|
| `resultDf` | Per-intersection, per-week: Actual vs. NBeats Forecast |
| `mapedf` | Per-intersection: DARTS MAPE and Custom MAPE (rounded to 2 decimals) |

Additional diagnostics computed:
- **Top 10 intersections by median volume** — visual check for over/underforecasting.
- **Weighted MAPE** — volume-weighted accuracy across all intersections: `sum(|Actual - Forecast|) / sum(Actual)`.

### 6. Output Files

| File | Description |
|---|---|
| `report_L5_NBeats.xlsx` | Full results in Excel format |
| `NBeats_Runs/L4/Backtest1_Store1.csv` | Forecast results for Backtest 1, Store 1 (CSV) |

---

## Key Notes & Observations

- **High MAPE intersections** tend to be low-volume items, which is expected behavior — small absolute errors inflate percentage metrics on near-zero denominators.
- There is a noted **slight overforecasting tendency** on high-volume intersections.
- The notebook filters out short series aggressively (< 52 weeks) to avoid noisy training signal.
- COVID-corrected actuals (`Actual Covid Corrected`) are used throughout to reduce pandemic-period distortion.
- 30 epochs was found to be sufficient based on training loss behavior; 50 epochs is the upper bound used during experimentation.

---

## Project Structure

```
.
├── NBeats__L3_(1).ipynb          # Main notebook
├── Items_at_L4_level.csv         # Input data (not included in repo)
└── NBeats_Runs/
    └── L4/
        └── Backtest1_Store1.csv  # Output forecasts
```

---

## References

- [N-BEATS: Neural basis expansion analysis for interpretable time series forecasting](https://arxiv.org/abs/1905.10437) — Oreshkin et al., 2020
- [Darts Documentation](https://unit8co.github.io/darts/) — Unit8
- [Darts NBEATSModel API](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.nbeats.html)
