"""Human-readable names for features, terms and models (used by the dashboard).

``kind`` tells the UI how to format a value:
  logratio  log(price / reference)  -> shown as a % difference
  ratio     price / reference       -> shown as a multiple (x)
  zscore    standard deviations
  vol       std of daily log returns -> %
  days      a count of days
  flag      0 / 1
  cat       a category (shown as text)
  num       a plain number
"""

from __future__ import annotations

# name -> (label, kind)
FEATURES: dict[str, tuple[str, str]] = {
    "r_lag_0": ("Price today vs 4-week median", "logratio"),
    "r_lag_1": ("Price 1 day ago vs median", "logratio"),
    "r_lag_2": ("Price 2 days ago vs median", "logratio"),
    "r_lag_5": ("Price 5 days ago vs median", "logratio"),
    "r_lag_10": ("Price 10 days ago vs median", "logratio"),
    "r_lag_20": ("Price 20 days ago vs median", "logratio"),
    "ret_1": ("Price change over 1 day", "logratio"),
    "ret_5": ("Price change over 5 days", "logratio"),
    "ret_10": ("Price change over 10 days", "logratio"),
    "ret_20": ("Price change over 20 days", "logratio"),
    "vol_10": ("Price volatility, 10 days", "vol"),
    "vol_20": ("Price volatility, 20 days", "vol"),
    "z_20": ("Price vs 20-day average (std devs)", "zscore"),
    "max_ratio_20": ("Highest price in 20 days vs median", "ratio"),
    "min_ratio_20": ("Lowest price in 20 days vs median", "ratio"),
    "days_since_last_spike": ("Days since the last spike", "days"),
    "is_imputed_recent": ("Recently missing prices", "num"),
    "spread_pettah": ("Colombo (Pettah) premium over Dambulla", "logratio"),
    "retail_margin": ("Retail margin over wholesale", "logratio"),
    "spread_pettah_chg5": ("Change in Colombo premium, 5 days", "logratio"),
    "retail_margin_chg5": ("Change in retail margin, 5 days", "logratio"),
    "basket_ratio": ("Other vegetables vs their medians", "logratio"),
    "upcountry_basket_ratio": ("Hill-country vegetables vs their medians", "logratio"),
    "dow": ("Day of week", "num"),
    "month": ("Month", "num"),
    "week_of_year": ("Week of year", "num"),
    "days_to_next_holiday": ("Days to next holiday", "days"),
    "days_since_last_holiday": ("Days since last holiday", "days"),
    "days_to_next_poya": ("Days to next Poya day", "days"),
    "is_festival_window": ("Inside a festival season", "flag"),
    "season": ("Cultivation season", "cat"),
    "monsoon_period": ("Monsoon period", "cat"),
    "item": ("Vegetable", "cat"),
}

MODELS = {
    "ebm": "EBM",
    "naive_persistence": "Naive persistence",
    "seasonal_naive": "Seasonal naive",
    "logistic": "Logistic regression",
    "svm_rbf": "SVM (RBF)",
    "random_forest": "Random forest",
    "linear": "Linear regression",
    "ridge": "Ridge regression",
    "svr_rbf": "SVR (RBF)",
}

SINHALA = {
    "Beans": "බෝංචි",
    "Brinjal": "වම්බටු",
    "Cabbage": "ගෝවා",
    "Carrot": "කැරට්",
    "Pumpkin": "වට්ටක්කා",
    "Tomato": "තක්කාලි",
}


def feature_label(name: str) -> str:
    return FEATURES.get(name, (name.replace("_", " "), "num"))[0]


def term_label(term: str) -> str:
    """'a & b' interaction terms become 'A × B'."""
    return " × ".join(feature_label(t) for t in term.split(" & "))


def feature_kind(name: str) -> str:
    return FEATURES.get(name, (name, "num"))[1]


def model_label(key: str) -> str:
    base = key.rsplit("_", 1)[0] if key.endswith(("_clf", "_reg")) else key
    return MODELS.get(base, base)
