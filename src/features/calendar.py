"""Calendar features (group D): holidays, Poya days, festival windows, agricultural seasons.

Why calendar features are NOT leakage even though they look forward ("days to next holiday"):
public holidays and Poya days are published in advance, so on day t everyone already knows when
the next one is. Leakage means using information that was *not* available at t - a known future
calendar is available.

Holidays come from the offline ``holidays`` package (``holidays.LK``), which includes every
Full Moon Poya Day, so no API calls and no hand-typed lists.

Seasons (Sri Lankan cultivation + monsoon calendar):
- Maha (Oct-Mar, north-east monsoon) / Yala (Apr-Sep, south-west monsoon)
- monsoon_period: NEM (Dec-Feb), FIM first inter-monsoon (Mar-Apr), SWM (May-Sep),
  SIM second inter-monsoon (Oct-Nov)
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from src.config import Config

MONSOON = {
    12: "NEM",
    1: "NEM",
    2: "NEM",
    3: "FIM",
    4: "FIM",
    5: "SWM",
    6: "SWM",
    7: "SWM",
    8: "SWM",
    9: "SWM",
    10: "SIM",
    11: "SIM",
}


def holiday_table(years: range) -> pd.DataFrame:
    """All Sri Lankan public/Poya holidays for ``years`` as (date, name), English names."""
    lk = holidays.LK(years=list(years), language="en_US")
    rows = [(pd.Timestamp(d), name) for d, names in lk.items() for name in names.split("; ")]
    return pd.DataFrame(rows, columns=["date", "name"]).sort_values("date").reset_index(drop=True)


def _days_to_next(dates: pd.DatetimeIndex, events: pd.DatetimeIndex) -> np.ndarray:
    """Calendar days from each date to the next event on or after it (0 on the event day)."""
    ev = events.sort_values().unique().to_numpy()
    pos = np.searchsorted(ev, dates.to_numpy(), side="left")
    out = np.full(len(dates), np.nan)
    ok = pos < len(ev)
    out[ok] = (ev[pos[ok]] - dates.to_numpy()[ok]) / np.timedelta64(1, "D")
    return out


def _days_since_last(dates: pd.DatetimeIndex, events: pd.DatetimeIndex) -> np.ndarray:
    """Calendar days since the most recent event on or before each date."""
    ev = events.sort_values().unique().to_numpy()
    pos = np.searchsorted(ev, dates.to_numpy(), side="right") - 1
    out = np.full(len(dates), np.nan)
    ok = pos >= 0
    out[ok] = (dates.to_numpy()[ok] - ev[pos[ok]]) / np.timedelta64(1, "D")
    return out


def _in_mmdd_window(dates: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    """True if MM-DD of each date is inside [start, end]; handles windows wrapping New Year."""
    mmdd = dates.strftime("%m-%d")
    if start <= end:
        return (mmdd >= start) & (mmdd <= end)
    return (mmdd >= start) | (mmdd <= end)


def _near(dates: pd.DatetimeIndex, events: pd.DatetimeIndex, half_width: int) -> np.ndarray:
    nxt = _days_to_next(dates, events)
    prv = _days_since_last(dates, events)
    return (np.nan_to_num(nxt, nan=1e9) <= half_width) | (np.nan_to_num(prv, nan=1e9) <= half_width)


def calendar_features(dates: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """One row per date with every group-D feature (plus the post_ditwah slice flag)."""
    dates = pd.DatetimeIndex(dates)
    hol = holiday_table(range(dates.year.min() - 1, dates.year.max() + 2))  # +-1 yr for edges
    all_days = pd.DatetimeIndex(hol["date"])
    poya = pd.DatetimeIndex(hol.loc[hol["name"].str.contains("Poya"), "date"])
    vesak = pd.DatetimeIndex(hol.loc[hol["name"].str.startswith("Vesak"), "date"])
    diwali = pd.DatetimeIndex(hol.loc[hol["name"].str.contains("Diwali|Deepavali"), "date"])
    c = cfg.features.calendar

    festival = (
        _in_mmdd_window(dates, *c.new_year_window)
        | _in_mmdd_window(dates, *c.xmas_window)
        | _near(dates, vesak, c.festival_half_width_days)
        | _near(dates, diwali, c.festival_half_width_days)
    )
    d0, d1 = (pd.Timestamp(x) for x in cfg.features.ditwah_window)
    return pd.DataFrame(
        {
            "date": dates,
            "dow": dates.dayofweek,
            "month": dates.month,
            "week_of_year": dates.isocalendar().week.to_numpy().astype(int),
            "days_to_next_holiday": _days_to_next(dates, all_days),
            "days_since_last_holiday": _days_since_last(dates, all_days),
            "days_to_next_poya": _days_to_next(dates, poya),
            "is_festival_window": festival.astype(int),
            "season": np.where(dates.month.isin([10, 11, 12, 1, 2, 3]), "Maha", "Yala"),
            "monsoon_period": dates.month.map(MONSOON).to_numpy(),
            "post_ditwah": ((dates >= d0) & (dates <= d1)).astype(int),
        }
    )
