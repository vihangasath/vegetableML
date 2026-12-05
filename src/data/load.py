"""Load the raw ``.rda`` file into a tidy long DataFrame and verify its SHA-256.

Why check a hash? A SHA-256 is a fingerprint of the file's exact bytes. Recording it in
``data/raw/SOURCE.md`` and re-checking it on every load guarantees that every number in the
report came from *this exact* file. If someone swaps or edits the data, the pipeline stops
instead of silently producing different results ("data provenance").

Why ``pyreadr``? The dataset ships as an R binary (``.rda``). pyreadr parses that format in
pure Python, so nobody needs R installed (hard constraint 7 in CLAUDE.md).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
import pyreadr

from src.config import Config

SHA_PATTERN = re.compile(r"\*\*SHA-256:\*\*\s*([0-9a-f]{64})")
COLUMNS = {"Date": "date", "Item": "item", "Type": "type", "Market": "market", "Price": "price"}


class DataIntegrityError(RuntimeError):
    """Raised when the raw data file does not match its recorded fingerprint."""


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks so large files don't fill memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha256(source_md: Path) -> str:
    """Read the recorded SHA-256 from ``SOURCE.md``."""
    match = SHA_PATTERN.search(source_md.read_text(encoding="utf-8"))
    if not match:
        raise DataIntegrityError(f"no '**SHA-256:** <hex>' line found in {source_md}")
    return match.group(1)


def verify_raw(path: Path, source_md: Path) -> str:
    """Return the file's SHA-256; raise :class:`DataIntegrityError` if it differs from SOURCE.md."""
    actual, expected = sha256_of(path), expected_sha256(source_md)
    if actual != expected:
        raise DataIntegrityError(
            f"{path} SHA-256 {actual[:12]}... does not match SOURCE.md {expected[:12]}... - "
            "the raw data changed. Restore the original file or re-document the new one."
        )
    return actual


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw frame: snake_case columns, datetime dates, stripped strings, float prices."""
    out = df.rename(columns=COLUMNS)[list(COLUMNS.values())].copy()
    out["date"] = pd.to_datetime(out["date"])
    for col in ("item", "type", "market"):
        out[col] = out[col].astype(str).str.strip()
    out["price"] = pd.to_numeric(out["price"], errors="coerce").astype(float)
    return out.sort_values(["item", "market", "type", "date"]).reset_index(drop=True)


def read_raw(path: Path) -> pd.DataFrame:
    """Read the single object stored in the ``.rda`` file and tidy it."""
    result = pyreadr.read_r(str(path))  # {object_name: DataFrame}
    if len(result) != 1:
        raise DataIntegrityError(f"expected one object in {path}, found {list(result)}")
    return tidy(next(iter(result.values())))


def load_prices(cfg: Config, verify: bool = True) -> pd.DataFrame:
    """Verify + read the raw dataset described by ``cfg.data.raw_path``."""
    path = cfg.path(cfg.data.raw_path)
    if verify:
        verify_raw(path, path.parent / "SOURCE.md")
    return read_raw(path)


def run(cfg: Config) -> pd.DataFrame:
    """Pipeline step: load the raw data and write ``data/interim/prices_long.parquet``."""
    df = load_prices(cfg)
    out = cfg.path("data/interim/prices_long.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    span = f"{df['date'].min():%Y-%m-%d} -> {df['date'].max():%Y-%m-%d}"
    print(f"[load] {len(df):,} rows, {span} -> {out}")
    return df
