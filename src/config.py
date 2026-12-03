"""Shared constants: paths, dates, environment parameters.

Everyone imports these values instead of copying them, so we are sure to use
the same dates and the same fees as the provided notebook.
"""
from pathlib import Path

import pandas as pd

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
EVAL_DIR = ROOT / "eval"
MODELS_DIR = ROOT / "models"

# --- Dates (UTC, start inclusive / end exclusive) -------------------------------
# Imposed test period: DO NOT CHANGE.
EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")
EVAL_END = pd.Timestamp("2026-09-17", tz="UTC")

# Training: 1 year before the test by default (as in the provided notebook).
# The assignment allows a longer period as long as it stays before the test:
# see load_dataset(train_years=...) and DECISIONS.md (D5).
DEFAULT_TRAIN_YEARS = 1
TRAIN_START = EVAL_START - pd.DateOffset(years=DEFAULT_TRAIN_YEARS)


def train_start_for(train_years: float) -> pd.Timestamp:
    """Start of training for a given length in years (e.g. 1, 2, 3, 1.5)."""
    return EVAL_START - pd.DateOffset(months=int(round(12 * train_years)))

# Validation: the last month before the test. Models are chosen on it;
# the test is used only once, at the end.
VAL_START = EVAL_START - pd.DateOffset(months=1)

# 7 extra days at the start to "warm up" the features (rolling windows).
WARMUP_DAYS = 7
DOWNLOAD_START = TRAIN_START - pd.Timedelta(days=WARMUP_DAYS)

# --- Environment (same as the provided notebook) --------------------------------
POSITIONS = [-1, 0, 0.5, 1, 2]
TRADING_FEES = 0.01 / 100            # 0.01% per buy / sell
BORROW_INTEREST_RATE = 0.0003 / 100  # 0.0003% per hour

# Number of hours in a year (to annualise the Sharpe ratio).
HOURS_PER_YEAR = 24 * 365
