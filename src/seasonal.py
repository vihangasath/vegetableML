"""Seasonal outlook for a future year (e.g. 2027): "when is each vegetable usually at risk?".

The data end on 2026-06-12 and the model forecasts one week ahead of a day with known prices, so
it cannot say what a specific day in 2027 will do. What it CAN say is how risky each time of year
usually is. Method ("analogue days"):

1. For each future day and vegetable, take real days from earlier years within +/- ``window_days``
   of the same date. Their price features (volatility, momentum, spreads...) describe market
   conditions that typically occur at that time of year.
2. Replace their calendar features by the future day's own (weekday, month, season, monsoon
   period, distance to the next holiday / Poya day, festival window). Holidays that move each
   year (Poya, Vesak, Deepavali) therefore land where they will in the target year.
3. Let the frozen EBM classifier score those analogue days and average: the typical chance of a
   spike. The spread across analogue days (p25-p75) is how much it varies from year to year.

A backtest applies the same method to the Test period using only data older than the Test block.
Everything is computed from frozen artifacts; no new prices are used.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from src.config import Config
from src.features.calendar import calendar_features, holiday_table

CALENDAR_COLS = [
    "dow",
    "month",
    "week_of_year",
    "days_to_next_holiday",
    "days_since_last_holiday",
    "days_to_next_poya",
    "is_festival_window",
    "season",
    "monsoon_period",
]
KEY_EVENTS = {  # label -> substring of the English holiday name
    "New Year": "Sinhala and Tamil New Year",
    "Vesak": "Vesak Full Moon Poya Day",
    "Deepavali": "Diwali",
    "Christmas": "Christmas Day",
}
MONSOON_NAME = {
    "NEM": "north-east monsoon",
    "FIM": "first inter-monsoon",
    "SWM": "south-west monsoon",
    "SIM": "second inter-monsoon",
}


def _doy_distance(a: np.ndarray, b: int) -> np.ndarray:
    d = np.abs(a - b)
    return np.minimum(d, 365 - d)


def target_days(year: int) -> pd.DatetimeIndex:
    """Trading-day proxy: every weekday of ``year`` (the market reports Monday to Friday)."""
    return pd.bdate_range(f"{year}-01-01", f"{year}-12-31")


def predict_analogues(
    clf,
    feats: pd.DataFrame,
    cal: pd.DataFrame,
    items: list[str],
    window: int,
    n_states: int,
    seed: int,
    cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Typical spike chance per (item, target day) using analogue days (see module docstring).

    ``cal`` is the calendar table of the target days (one row per day). Calendar values that are
    unknown (NaN, e.g. 'next holiday' after the last published one) keep the analogue's own value.
    """
    rng = np.random.default_rng(seed)
    pool = feats[feats["m_t"].notna()]
    if cutoff is not None:
        pool = pool[pool["date"] <= cutoff]
    cal = cal.set_index("date")
    cols = [c for c in CALENDAR_COLS if c in clf.features]
    parts = []
    for item in items:
        rows = pool[pool["item"] == item].reset_index(drop=True)
        doy = rows["date"].dt.dayofyear.to_numpy()
        for day in cal.index:
            idx = np.flatnonzero(_doy_distance(doy, day.dayofyear) <= window)
            if len(idx) == 0:
                continue
            pick = rng.choice(idx, size=min(n_states, len(idx)), replace=False)
            sample = rows.iloc[pick].copy()
            sample["_target"] = day
            parts.append(sample)
    frame = pd.concat(parts, ignore_index=True)
    for c in cols:
        future = frame["_target"].map(cal[c])
        frame[c] = future.where(future.notna(), frame[c])
    frame["_p"] = clf.predict(frame)
    g = frame.groupby(["item", "_target"])["_p"]
    out = g.agg(
        mean="mean", p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75), n="size"
    )
    return out.reset_index().rename(columns={"_target": "date"})


# ------------------------------------------------------------------ aggregation


def weekly(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.assign(start=daily["date"].dt.to_period("W-SUN").dt.start_time)
    return d.groupby("start")[["mean", "p25", "p75"]].mean().reset_index()


def monthly(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.assign(month=daily["date"].dt.month)
    return d.groupby("month")[["mean", "p25", "p75"]].mean().reset_index()


def watch_windows(
    wk: pd.DataFrame, ratio: float, events: list[dict], cal: pd.DataFrame, top: int = 3
) -> list[dict]:
    """Runs of consecutive weeks whose chance is >= ``ratio`` x the yearly average."""
    avg = wk["mean"].mean()
    hot = (wk["mean"] >= ratio * avg).to_numpy()
    runs, i = [], 0
    while i < len(wk):
        if hot[i]:
            j = i
            while j + 1 < len(wk) and (hot[j + 1] or (j + 2 < len(wk) and hot[j + 2])):
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    out = []
    for i, j in runs:
        seg = wk.iloc[i : j + 1]
        start, end = seg["start"].iloc[0], seg["start"].iloc[-1] + pd.Timedelta(days=6)
        inside = [
            e["label"]
            for e in events
            if start <= pd.Timestamp(e["date"]) <= end + pd.Timedelta(days=3)
        ]
        mid = cal[(cal["date"] >= start) & (cal["date"] <= end)]
        monsoon = MONSOON_NAME.get(mid["monsoon_period"].mode().iloc[0]) if len(mid) else None
        out.append(
            {
                "start": start,
                "end": end,
                "mean": float(seg["mean"].mean()),
                "vs_average": float(seg["mean"].mean() / avg),
                "events": sorted(set(inside)),
                "monsoon": monsoon,
            }
        )
    return sorted(out, key=lambda w: -w["mean"])[:top]


def key_events(year: int) -> list[dict]:
    hol = holiday_table(range(year, year + 1))
    out = []
    for label, needle in KEY_EVENTS.items():
        hit = hol[hol["name"].str.contains(needle, regex=False)]
        if len(hit):
            out.append({"label": label, "date": hit["date"].iloc[0], "name": hit["name"].iloc[0]})
    return sorted(out, key=lambda e: e["date"])


# ------------------------------------------------------------------ backtest


def backtest(clf, feats: pd.DataFrame, cfg: Config, window: int, n_states: int) -> dict:
    """Same method on the Test block, using only analogue days older than the Test block."""
    test = feats[(feats["split"] == "test") & feats["y_spike"].notna()]
    cal = test[["date", *[c for c in CALENDAR_COLS if c in clf.features]]].drop_duplicates("date")
    pred = predict_analogues(
        clf,
        feats,
        cal,
        sorted(test["item"].unique()),
        window,
        n_states,
        cfg.seed,
        cutoff=pd.Timestamp(cfg.splits.test_start) - pd.Timedelta(days=1),
    )
    pred["month"] = pred["date"].dt.to_period("M").astype(str)
    p = pred.groupby(["item", "month"])["mean"].mean()
    t = test.assign(month=test["date"].dt.to_period("M").astype(str))
    actual = t.groupby(["item", "month"])["y_spike"].mean()
    # simple alternative: how often it spiked in that calendar month in earlier years
    old = feats[(feats["date"] < pd.Timestamp(cfg.splits.test_start)) & feats["y_spike"].notna()]
    hist = old.assign(m=old["date"].dt.month).groupby(["item", "m"])["y_spike"].mean()
    h = pd.Series({(i, mo): hist.get((i, int(mo[5:7])), np.nan) for i, mo in actual.index})
    both = pd.DataFrame({"pred": p, "actual": actual, "hist": h}).dropna()
    rho = lambda a, b: float(both[a].corr(both[b], method="spearman"))  # noqa: E731
    return {
        "period": [str(cfg.splits.test_start), str(cfg.splits.test_end)],
        "pairs": int(len(both)),
        "predicted_rate": float(both["pred"].mean()),
        "actual_rate": float(both["actual"].mean()),
        "spearman_model": rho("pred", "actual"),
        "spearman_history_only": rho("hist", "actual"),
        "mean_abs_error_model": float((both["pred"] - both["actual"]).abs().mean()),
        "mean_abs_error_history_only": float((both["hist"] - both["actual"]).abs().mean()),
    }


# ------------------------------------------------------------------ pipeline step


def build(cfg: Config) -> dict:
    from src.models.ebm import load

    o = cfg.outlook
    feats = pd.read_parquet(cfg.path("models/serving_features.parquet"))
    clf = load(cfg.path("models/ebm_clf.pkl"))
    meta = json.loads(cfg.path("models/metadata.json").read_text())
    items = sorted(feats["item"].unique())
    days = target_days(o.year)
    cal = calendar_features(days, cfg)
    events = key_events(o.year)
    daily = predict_analogues(clf, feats, cal, items, o.window_days, o.n_states, cfg.seed)
    labelled = feats[feats["y_spike"].notna()]
    out_items = {}
    for item in items:
        d = daily[daily["item"] == item]
        wk, mo = weekly(d), monthly(d)
        hist = labelled[labelled["item"] == item]
        hist_rate = hist.groupby(hist["date"].dt.month)["y_spike"].agg(["mean", "size"])
        mo["hist_rate"] = mo["month"].map(hist_rate["mean"])
        mo["hist_n"] = mo["month"].map(hist_rate["size"])
        out_items[item] = {
            "average": float(d["mean"].mean()),
            "historical_average": float(hist["y_spike"].mean()),
            "weekly": wk.to_dict("list"),
            "months": mo.to_dict("records"),
            "windows": watch_windows(wk, o.watch_ratio, events, cal),
        }
    result = {
        "year": o.year,
        "data_end": meta["test_period"][1],
        "method": {
            "window_days": o.window_days,
            "n_states": o.n_states,
            "watch_ratio": o.watch_ratio,
        },
        "events": events,
        "items": out_items,
        "backtest": backtest(clf, feats, cfg, o.window_days, o.n_states),
    }
    return result


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, date)):
        return pd.Timestamp(obj).strftime("%Y-%m-%d")
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def run(cfg: Config) -> dict:
    """Pipeline step: write ``reports/seasonal_outlook.json`` (served by the dashboard)."""
    res = _jsonable(build(cfg))
    path = cfg.path("reports/seasonal_outlook.json")
    path.write_text(json.dumps(res), encoding="utf-8")
    bt = res["backtest"]
    print(
        f"[outlook] {res['year']} seasonal outlook -> {path}; backtest Spearman "
        f"{bt['spearman_model']:.2f} (history-only {bt['spearman_history_only']:.2f})"
    )
    return res


if __name__ == "__main__":
    run(__import__("src.config", fromlist=["load_config"]).load_config())
