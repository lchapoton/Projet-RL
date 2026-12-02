"""Constantes partagées : chemins, dates, paramètres de l'environnement.

Tout le monde importe ces valeurs plutôt que de les recopier : on est sûrs
d'utiliser les mêmes dates et les mêmes frais que le notebook fourni.
"""
from pathlib import Path

import pandas as pd

# --- Chemins -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
EVAL_DIR = ROOT / "eval"
MODELS_DIR = ROOT / "models"

# --- Dates (UTC, début inclus / fin exclue) ------------------------------------
# Période de test imposée : NE PAS MODIFIER.
EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")
EVAL_END = pd.Timestamp("2026-09-17", tz="UTC")

# Entraînement : 1 an avant le test par défaut (comme le notebook fourni).
# La consigne autorise une période plus longue tant qu'elle reste avant le test :
# voir load_dataset(train_years=...) et DECISIONS.md (D5).
DEFAULT_TRAIN_YEARS = 1
TRAIN_START = EVAL_START - pd.DateOffset(years=DEFAULT_TRAIN_YEARS)


def train_start_for(train_years: float) -> pd.Timestamp:
    """Début du train pour une durée donnée en années (ex. 1, 2, 3, 1.5)."""
    return EVAL_START - pd.DateOffset(months=int(round(12 * train_years)))

# Validation : le dernier mois avant le test. On choisit les modèles dessus,
# le test n'est utilisé qu'une seule fois à la fin.
VAL_START = EVAL_START - pd.DateOffset(months=1)

# 7 jours de plus au début pour "chauffer" les features (rolling windows).
WARMUP_DAYS = 7
DOWNLOAD_START = TRAIN_START - pd.Timedelta(days=WARMUP_DAYS)

# --- Environnement (identique au notebook fourni) ------------------------------
POSITIONS = [-1, 0, 0.5, 1, 2]
TRADING_FEES = 0.01 / 100            # 0,01 % par achat / vente
BORROW_INTEREST_RATE = 0.0003 / 100  # 0,0003 % par heure

# Nombre d'heures dans une année (pour annualiser le Sharpe).
HOURS_PER_YEAR = 24 * 365
