"""Données : téléchargement Binance, features, découpage train / validation / test.

Usage typique :

    from src.data import load_dataset
    ds = load_dataset(feature_set="base")      # ou "extended"
    ds.train, ds.val, ds.test, ds.train_full   # DataFrames prêts pour l'env

Le téléchargement reprend exactement la logique du notebook fourni
(API publique Binance, vérification de chaque bougie horaire, cache .pkl).
"""
from __future__ import annotations

import json
import ssl
import time
from dataclasses import dataclass, field
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from . import config as C

BINANCE_URL = "https://data-api.binance.vision/api/v3/klines?"
OHLCV = ["open", "high", "low", "close", "volume"]


# =============================================================================
# 1. Téléchargement + validation (copie fidèle du notebook fourni)
# =============================================================================
def validate_hourly(frame: pd.DataFrame, start, end, label: str, verbose: bool = True) -> None:
    """Lève une erreur s'il manque une heure ou si une bougie est incohérente."""
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    missing = expected.difference(frame.index)
    unexpected = frame.index.difference(expected)
    if (frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing
            or len(missing) or len(unexpected)):
        raise ValueError(f"{label}: incomplete/invalid hourly data; "
                         f"missing={len(missing)}, unexpected={len(unexpected)}, "
                         f"first missing={missing[:5].tolist()}")
    values = frame[OHLCV]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{label}: non-finite OHLCV values")
    if ((values[["open", "high", "low", "close"]] <= 0).any().any()
            or (values["volume"] < 0).any()
            or (values["high"] < values[["open", "low", "close"]].max(axis=1)).any()
            or (values["low"] > values[["open", "high", "close"]].min(axis=1)).any()):
        raise ValueError(f"{label}: invalid OHLCV values")
    if verbose:
        print(f"{label}: {len(frame):,} candles, {frame.index.min()} to {frame.index.max()}; no missing hours")


def _download_binance(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    import certifi  # import local : seulement utile au téléchargement

    rows = []
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    ctx = ssl.create_default_context(cafile=certifi.where())
    while cursor < end_ms:
        query = urlencode(dict(symbol="BTCUSDT", interval="1h", startTime=cursor,
                               endTime=end_ms - 1, limit=1000))
        with urlopen(BINANCE_URL + query, timeout=30, context=ctx) as response:
            batch = json.load(response)
        if not isinstance(batch, list) or not batch:
            raise RuntimeError(f"Binance returned no usable data at {cursor}: {batch}")
        next_cursor = int(batch[-1][0]) + 3_600_000
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination did not advance")
        rows.extend(batch)
        cursor = next_cursor
        time.sleep(0.1)
    df = pd.DataFrame([row[1:6] for row in rows], columns=OHLCV, dtype=float,
                      index=pd.to_datetime([row[0] for row in rows], unit="ms", utc=True))
    df.index.name = "date_open"
    df["date_close"] = pd.to_datetime([row[6] for row in rows], unit="ms", utc=True)
    return df


def make_synthetic_ohlcv(start, end, seed: int = 0) -> pd.DataFrame:
    """Fausses bougies BTC (marche aléatoire), au même format que Binance.

    UNIQUEMENT pour tester le code sans internet. Ne jamais l'utiliser pour
    entraîner ou évaluer l'agent du rendu.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h", inclusive="left")
    n = len(idx)
    sub = 12  # 12 sous-pas par heure pour construire high / low
    log_ret = rng.normal(0.0, 0.006 / np.sqrt(sub), size=(n, sub))
    path = 60_000 * np.exp(np.cumsum(log_ret.ravel())).reshape(n, sub)
    close = path[:, -1]
    open_ = np.concatenate([[60_000.0], close[:-1]])
    high = np.maximum(path.max(axis=1), open_)
    low = np.minimum(path.min(axis=1), open_)
    volume = rng.lognormal(mean=7.0, sigma=0.5, size=n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume},
                      index=idx)
    df.index.name = "date_open"
    df["date_close"] = idx + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    return df


def _find_cache(start, end):
    """Un fichier en cache qui couvre [start, end) (ex. un cache 3 ans sert aussi pour 1 an)."""
    for path in sorted(C.DATA_DIR.glob("binance-BTCUSDT-1h-*-*.pkl")):
        try:
            _, _, _, s, e = path.stem.split("-")
            s, e = pd.Timestamp(s, tz="UTC"), pd.Timestamp(e, tz="UTC")
        except ValueError:
            continue
        if s <= start and e >= end:
            return path
    return None


def load_raw(start=C.DOWNLOAD_START, end=C.EVAL_END, synthetic: bool = False,
             verbose: bool = True) -> pd.DataFrame:
    """Bougies horaires brutes [start, end), depuis le cache si possible, sinon Binance."""
    if synthetic:
        df = make_synthetic_ohlcv(start, end)
        if verbose:
            print("ATTENTION : données SYNTHÉTIQUES (test du code uniquement)")
        validate_hourly(df, start, end, "Synthetic data", verbose)
        return df

    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = _find_cache(start, end)
    if cache is not None:
        df = pd.read_pickle(cache)
        df = df.loc[(df.index >= start) & (df.index < end)]
    else:
        if verbose:
            print(f"Téléchargement depuis Binance ({start:%Y-%m-%d} -> {end:%Y-%m-%d})...")
        df = _download_binance(start, end)
        df.to_pickle(C.DATA_DIR / f"binance-BTCUSDT-1h-{start:%Y%m%d}-{end:%Y%m%d}.pkl")
    validate_hourly(df, start, end, "Downloaded data", verbose)
    return df


# =============================================================================
# 2. Features (toutes causales : uniquement le présent et le passé)
# =============================================================================
def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Les 5 features du notebook fourni, à l'identique (= baseline)."""
    df = df.copy()
    df["feature_close"] = df["close"].pct_change()
    df["feature_open"] = df["open"] / df["close"]
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()
    return df


def add_extended_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features de base + tendance, volatilité, momentum, calendrier (expérience E2).

    La plus longue fenêtre fait 168 h (7 jours), d'où les 7 jours de warm-up.
    """
    df = add_base_features(df)
    close = df["close"]
    log_close = np.log(close)
    ret_1h = log_close.diff()

    # Rendements passés sur plusieurs horizons (en log)
    for h in (6, 24, 72, 168):
        df[f"feature_ret_{h}h"] = log_close - log_close.shift(h)

    # Volatilité réalisée
    df["feature_vol_24h"] = ret_1h.rolling(24).std()
    df["feature_vol_168h"] = ret_1h.rolling(168).std()

    # Écart à la moyenne mobile
    for h in (24, 168):
        df[f"feature_dist_sma_{h}h"] = close / close.rolling(h).mean() - 1

    # RSI 14 ramené dans [-1, 1]
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    df["feature_rsi_14"] = (rsi - 50) / 50

    # MACD normalisé par le prix
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / close
    df["feature_macd"] = macd
    df["feature_macd_signal"] = macd.ewm(span=9, adjust=False).mean()

    # Amplitude de la bougie et volume relatif (log)
    df["feature_range"] = (df["high"] - df["low"]) / close
    log_vol = np.log1p(df["volume"])
    df["feature_volume_z"] = (log_vol - log_vol.rolling(168).mean()) / log_vol.rolling(168).std()

    # Calendrier (cyclique)
    hour = df.index.hour
    dow = df.index.dayofweek
    df["feature_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["feature_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["feature_dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["feature_dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return df


FEATURE_SETS = {"base": add_base_features, "extended": add_extended_features}


def add_lagged_features(df: pd.DataFrame, lags: int, cols: list[str] | None = None) -> pd.DataFrame:
    """Mémoire du passé (E4) : ajoute les valeurs des `lags` heures précédentes.

    Équivalent causal du paramètre `windows` de l'env, sans son défaut : avec
    `windows=N`, l'env démarre l'épisode à l'indice N-1, donc l'évaluation sur le
    test ne couvrirait plus les 744 heures imposées. Ici les décalages sont
    calculés sur les données (y compris le warm-up avant chaque période),
    l'épisode garde sa longueur complète.
    Par défaut on décale les features les plus informatives à court terme
    (rendement, amplitude de la bougie, volume) plutôt que toutes.
    """
    df = df.copy()
    if cols is None:
        cols = [c for c in ("feature_close", "feature_high", "feature_low", "feature_volume")
                if c in df.columns]
    for lag in range(1, lags + 1):
        for c in cols:
            df[f"{c}_lag{lag}"] = df[c].shift(lag)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Colonnes lues par l'env (il prend toutes celles qui contiennent 'feature')."""
    return [c for c in df.columns if "feature" in c]


# =============================================================================
# 3. Normalisation (statistiques calculées sur le TRAIN uniquement)
# =============================================================================
@dataclass
class Normalizer:
    """z-score par feature, appris sur le train puis appliqué partout (expérience E3)."""
    clip: float = 5.0
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "Normalizer":
        cols = feature_columns(df)
        self.mean = df[cols].mean().to_dict()
        self.std = df[cols].std().replace(0, 1.0).to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c, m in self.mean.items():
            df[c] = ((df[c] - m) / self.std[c]).clip(-self.clip, self.clip)
        return df


# =============================================================================
# 4. Découpage
# =============================================================================
@dataclass
class Fold:
    """Un découpage walk-forward : on entraîne sur `train`, on valide sur `val`."""
    name: str
    train: pd.DataFrame
    val: pd.DataFrame


@dataclass
class Dataset:
    train: pd.DataFrame       # entraînement (sans le mois de validation)
    val: pd.DataFrame         # validation : choix des modèles et hyperparamètres
    train_full: pd.DataFrame  # train + val : pour ré-entraîner le modèle final
    test: pd.DataFrame        # période imposée, utilisée UNE fois à la fin
    feature_set: str
    train_years: float = C.DEFAULT_TRAIN_YEARS
    normalizer: Normalizer | None = None
    _unnormalized: pd.DataFrame | None = None  # train+val avant normalisation (pour les folds)
    test_start: pd.Timestamp = C.EVAL_START    # début du test (fin des folds de validation)

    @property
    def features(self) -> list[str]:
        return feature_columns(self.train)

    def summary(self) -> pd.DataFrame:
        rows = []
        for name in ("train", "val", "train_full", "test"):
            d = getattr(self, name)
            rows.append({"split": name, "start": d.index.min(), "end": d.index.max(),
                         "hours": len(d),
                         "market_return": d["close"].iloc[-1] / d["close"].iloc[0] - 1})
        return pd.DataFrame(rows).set_index("split")

    def walk_forward(self, n_folds: int = 3, val_months: int = 1) -> list[Fold]:
        """Validation sur plusieurs mois consécutifs avant le test (voir DECISIONS.md, D6).

        Fold 1 = la validation standard (17/07 -> 16/08/2026). Le fold k valide sur
        le mois précédent et s'entraîne sur tout ce qui est avant. Aucun fold ne
        voit le futur de sa validation. Si les données sont normalisées, les
        statistiques sont recalculées sur le train de chaque fold.
        """
        base = self._unnormalized if self._unnormalized is not None else self.train_full
        start = base.index.min()
        folds = []
        for k in range(n_folds):
            val_end = self.test_start - pd.DateOffset(months=k * val_months)
            val_start = val_end - pd.DateOffset(months=val_months)
            train = base.loc[(base.index >= start) & (base.index < val_start)].copy()
            val = base.loc[(base.index >= val_start) & (base.index < val_end)].copy()
            if len(train) < 24 * 30:
                raise ValueError(f"Fold {k + 1} : moins d'un mois de train, réduire n_folds")
            if self.normalizer is not None:
                norm = Normalizer(clip=self.normalizer.clip).fit(train)
                train, val = norm.transform(train), norm.transform(val)
            folds.append(Fold(f"fold{k + 1} ({val_start:%Y-%m-%d})", train, val))
        return folds


def load_dataset(feature_set: str = "base", normalize: bool = False,
                 train_years: float = C.DEFAULT_TRAIN_YEARS,
                 synthetic: bool = False, verbose: bool = True, lags: int = 0,
                 test_start=None, test_end=None) -> Dataset:
    """Point d'entrée unique : bougies -> features -> découpage -> (normalisation).

    train_years : durée de train+val avant le test (1 = consigne, 3 = expérience E16).
    test_start / test_end : par défaut la période de test imposée (C.EVAL_START / C.EVAL_END).
        Les changer ne sert qu'à l'analyse post-test (D17) : tout le découpage
        (train, validation, folds) est alors décalé pour finir avant `test_start`.
    """
    test_start = C.EVAL_START if test_start is None else pd.Timestamp(test_start, tz="UTC")
    test_end = C.EVAL_END if test_end is None else pd.Timestamp(test_end, tz="UTC")
    val_start = test_start - pd.DateOffset(months=1)
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set doit être dans {list(FEATURE_SETS)}")

    train_start = test_start - pd.DateOffset(months=int(round(12 * train_years)))
    # Les features décalées (E4) allongent le warm-up de `lags` heures (arrondi au jour supérieur).
    extra_days = -(-lags // 24) if lags else 0
    download_start = train_start - pd.Timedelta(days=C.WARMUP_DAYS + extra_days)
    raw = load_raw(start=download_start, end=test_end, synthetic=synthetic, verbose=verbose)
    df = FEATURE_SETS[feature_set](raw)
    if lags:
        df = add_lagged_features(df, lags)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    def _slice(start, end):
        return df.loc[(df.index >= start) & (df.index < end)].copy()

    train = _slice(train_start, val_start)
    val = _slice(val_start, test_start)
    train_full = _slice(train_start, test_start)
    test = _slice(test_start, test_end)

    # Mêmes contrôles que le notebook : aucune heure manquante, aucun chevauchement.
    validate_hourly(train_full, train_start, test_start, "Train+val", verbose)
    validate_hourly(test, test_start, test_end, "Test", verbose)
    assert train.index.max() < val.index.min(), "Train/val overlap"
    assert train_full.index.max() < test.index.min(), "Train/test overlap"

    unnormalized = train_full
    normalizer = None
    if normalize:
        normalizer = Normalizer().fit(train)
        train, val, train_full, test = (normalizer.transform(d) for d in (train, val, train_full, test))

    label = feature_set + (f"+lags{lags}" if lags else "")
    return Dataset(train, val, train_full, test, label, train_years, normalizer, unnormalized, test_start)
