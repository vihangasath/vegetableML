"""Data profiling (task T2): understand the data before modelling it.

Writes ``reports/data_profile.md`` and one price plot per item to ``reports/figures/``.

Key idea - the *trading-day index*: the market is closed on Sundays, many holidays and some
other days, so calendar days are the wrong clock. A "trading day" is any date on which the
Dambulla report has at least one price. Coverage, horizons and rolling windows are all
counted in trading days, so a 5-day horizon always means "5 market days ahead".
"""

from __future__ import annotations

from datetime import date

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed (works in CI / Docker)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import Config  # noqa: E402
from src.data.load import load_prices  # noqa: E402

KEYS = ["item", "market", "type"]


def trading_days(df: pd.DataFrame, market: str) -> pd.DatetimeIndex:
    """Dates on which ``market`` reported at least one non-missing price."""
    d = df.loc[(df["market"] == market) & df["price"].notna(), "date"]
    return pd.DatetimeIndex(sorted(d.unique()), name="date")


def coverage_table(df: pd.DataFrame, days: pd.DatetimeIndex, start: date) -> pd.DataFrame:
    """Per (item, market, type): first/last date and share of trading days since ``start`` priced.

    Rows absent from the long file count as missing, exactly like explicit NA prices.
    """
    window = days[days >= pd.Timestamp(start)]
    observed = df[df["price"].notna()]
    first_last = observed.groupby(KEYS)["date"].agg(first="min", last="max")
    in_window = observed[observed["date"].isin(window)].groupby(KEYS)["date"].nunique()
    out = first_last.join(in_window.rename("days_with_price")).fillna({"days_with_price": 0})
    out["days_with_price"] = out["days_with_price"].astype(int)
    out["coverage"] = out["days_with_price"] / len(window)
    return out.reset_index().sort_values(KEYS)


def price_stats(series: pd.DataFrame) -> pd.DataFrame:
    """min / median / max price and count of observations per item."""
    return (
        series.groupby("item")["price"]
        .agg(n="count", min="min", median="median", max="max")
        .round(1)
        .reset_index()
    )


def suspect_outliers(prices: pd.Series, factor: float) -> pd.Series:
    """Boolean mask: value > factor x BOTH neighbours, or < 1/factor of both.

    A genuine spike lasts several days, so its neighbours are high too and it is NOT flagged.
    A one-day x10 typo that reverts the next day IS flagged. Neighbours are the previous/next
    *observed* values (missing days skipped).
    """
    s = prices.dropna()
    prev, nxt = s.shift(1), s.shift(-1)
    up = (s > factor * prev) & (s > factor * nxt)
    down = (s < prev / factor) & (s < nxt / factor)
    return (up | down).reindex(prices.index, fill_value=False)


def weekday_counts(days: pd.DatetimeIndex) -> pd.Series:
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return pd.Series(days.dayofweek).value_counts().reindex(range(7), fill_value=0).set_axis(names)


def gap_summary(days: pd.DatetimeIndex) -> pd.Series:
    """Calendar days between consecutive trading days (1 = next day, 3 = over a weekend, ...)."""
    return pd.Series(days[1:] - days[:-1]).dt.days.value_counts().sort_index()


def trading_days_per_week(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Median number of trading days per ISO week, by year - used to choose the horizon h."""
    s = pd.Series(1, index=days)
    iso = days.isocalendar()
    per_week = s.groupby([iso["year"].values, iso["week"].values]).sum()
    per_week.index.names = ["year", "week"]
    return per_week.groupby("year").agg(["median", "mean"]).round(2)


def select_items(cov: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Candidate items at the target market/type, ranked by coverage, with keep/drop decision."""
    t = cov[
        (cov["market"] == cfg.data.market_target)
        & (cov["type"] == cfg.data.type_target)
        & cov["item"].isin(cfg.data.candidate_items)
    ].sort_values("coverage", ascending=False)
    t = t.assign(meets_threshold=t["coverage"] >= cfg.data.min_coverage)
    rank = t["meets_threshold"].cumsum()
    t = t.assign(selected=t["meets_threshold"] & (rank <= cfg.data.max_items))
    return t.reset_index(drop=True)


def _plot_item(df: pd.DataFrame, item: str, cfg: Config, path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for (market, typ), style in {
        (cfg.data.market_target, cfg.data.type_target): dict(color="#0072B2", lw=0.9),
        ("Pettah", "Wholesale"): dict(color="#E69F00", lw=0.6, alpha=0.6),
    }.items():
        s = df[(df["item"] == item) & (df["market"] == market) & (df["type"] == typ)]
        ax.plot(s["date"], s["price"], label=f"{market} {typ.lower()}", **style)
    for name, start in [("calib", cfg.splits.calib_start), ("test", cfg.splits.test_start)]:
        ax.axvline(pd.Timestamp(start), color="grey", ls="--", lw=0.8)
        ax.text(pd.Timestamp(start), ax.get_ylim()[1] * 0.95, f" {name}", fontsize=8, color="grey")
    ax.set(title=f"{item} - daily wholesale price", ylabel="Price (Rs./kg)", xlabel="Date")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def run(cfg: Config) -> pd.DataFrame:
    """Pipeline step: write the data profile report + plots. Returns the item selection table."""
    df = load_prices(cfg)
    days = trading_days(df, cfg.data.market_target)
    cov = coverage_table(df, days, cfg.data.coverage_start)
    target = df[(df["market"] == cfg.data.market_target) & (df["type"] == cfg.data.type_target)]
    stats = price_stats(target)
    sel = select_items(cov, cfg)

    outliers = (
        target.groupby("item")["price"]
        .apply(lambda s: int(suspect_outliers(s, cfg.data.outlier_factor).sum()))
        .rename("suspect_outliers")
        .reset_index()
    )
    stats = stats.merge(outliers, on="item")

    fig_dir = cfg.path("reports/figures/profile")
    fig_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(df["item"].unique()):
        slug = item.replace(" ", "_").replace("(", "").replace(")", "")
        _plot_item(df, item, cfg, fig_dir / f"price_{slug}.png")

    gaps = gap_summary(days)
    long_gaps = pd.DataFrame({"before": days[:-1], "after": days[1:]})
    long_gaps["calendar_days"] = (long_gaps["after"] - long_gaps["before"]).dt.days
    long_gaps = long_gaps[long_gaps["calendar_days"] > 7]
    tdw = trading_days_per_week(days)
    cov_fmt = cov.assign(
        first=cov["first"].dt.strftime("%Y-%m-%d"), last=cov["last"].dt.strftime("%Y-%m-%d")
    )

    lines = [
        "# Data profile",
        "",
        "Generated by `python -m src.pipeline --steps data` (src/data/profile.py). "
        "Do not edit by hand.",
        "",
        "## Overview",
        f"- Rows: {len(df):,} (long format: date x item x market x type)",
        f"- Date range: {df['date'].min():%Y-%m-%d} -> {df['date'].max():%Y-%m-%d}",
        f"- Items ({df['item'].nunique()}): {', '.join(sorted(df['item'].unique()))}",
        f"- Missing prices (explicit NA): {df['price'].isna().mean():.1%} of rows",
        f"- {cfg.data.market_target} trading days: {len(days):,}",
        "",
        "## Trading calendar",
        "Trading days by weekday:",
        "",
        _md(weekday_counts(days).rename("trading_days").rename_axis("weekday").reset_index()),
        "",
        "Calendar-day gap between consecutive trading days (count of occurrences):",
        "",
        _md(gaps.rename("count").rename_axis("gap_days").reset_index()),
        "",
        f"Gaps longer than 7 calendar days ({len(long_gaps)}):",
        "",
        _md(
            long_gaps.assign(
                before=long_gaps["before"].dt.strftime("%Y-%m-%d"),
                after=long_gaps["after"].dt.strftime("%Y-%m-%d"),
            )
        )
        if len(long_gaps)
        else "_none_",
        "",
        "Trading days per ISO week, by year "
        "(used to set the horizon `h` so it spans ~7 calendar days):",
        "",
        tdw.reset_index().rename(columns={"index": "year"}).to_markdown(index=False),
        "",
        f"## Coverage since {cfg.data.coverage_start} (share of trading days with a price)",
        "",
        _md(cov_fmt),
        "",
        f"## {cfg.data.market_target} {cfg.data.type_target.lower()} prices (Rs./kg)",
        f"`suspect_outliers` = one-day values > {cfg.data.outlier_factor}x both neighbours "
        f"(or < 1/{cfg.data.outlier_factor:g}); fixed in T3.",
        "",
        _md(stats, floatfmt=".1f"),
        "",
        "## Item selection",
        f"Rule: local candidates only, coverage >= {cfg.data.min_coverage:.0%} since "
        f"{cfg.data.coverage_start}, at most {cfg.data.max_items} items, highest coverage first.",
        "",
        _md(
            sel.assign(
                first=sel["first"].dt.strftime("%Y-%m-%d"), last=sel["last"].dt.strftime("%Y-%m-%d")
            )
        ),
        "",
        "## Figures",
        "One plot per item in `reports/figures/profile/` (Dambulla wholesale vs Pettah wholesale, "
        "with calibration/test boundaries).",
        "",
    ]
    out = cfg.path("reports/data_profile.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[profile] wrote {out} and {df['item'].nunique()} plots in {fig_dir}")
    return sel
