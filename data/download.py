"""Download raw data into data/raw/.

Dataset A: Lending Club accepted loans 2007-2018 (Kaggle wordsforthewise/lending-club).
Dataset B: UCI Default of Credit Card Clients (id 350) via ucimlrepo.

Requires ~/.kaggle/kaggle.json. Raw files are git-ignored.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import CFG, path  # noqa: E402


def download_lending_club() -> Path:
    target = path("lc_raw_file")
    raw_dir = path("raw_dir")
    partial = raw_dir / (CFG["data"]["kaggle_file"] + ".kaggle-partial")
    if target.exists() and not partial.exists():
        print(f"[download] Lending Club already present: {target}")
        return target
    print("[download] Fetching Lending Club from Kaggle ...")
    subprocess.run(
        [sys.executable, "-m", "kaggle", "datasets", "download",
         "-d", CFG["data"]["kaggle_dataset"],
         "-f", CFG["data"]["kaggle_file"],
         "-p", str(raw_dir)],
        check=True,
    )
    # Kaggle may wrap a single file in a zip named after the file.
    zipped = raw_dir / (CFG["data"]["kaggle_file"] + ".zip")
    if zipped.exists():
        import zipfile
        with zipfile.ZipFile(zipped) as z:
            z.extractall(raw_dir)
        zipped.unlink()
    if not target.exists():
        raise FileNotFoundError(f"Expected {target} after Kaggle download; got {list(raw_dir.iterdir())}")
    print(f"[download] Lending Club saved: {target} ({target.stat().st_size / 1e6:.0f} MB)")
    return target


def download_uci() -> Path:
    target = path("uci_raw_file")
    if target.exists():
        print(f"[download] UCI already present: {target}")
        return target
    from ucimlrepo import fetch_ucirepo

    print("[download] Fetching UCI Default of Credit Card Clients ...")
    ds = fetch_ucirepo(id=CFG["data"]["uci_id"])
    df = ds.data.features.copy()
    df["default_next_month"] = ds.data.targets.iloc[:, 0].values
    # ucimlrepo returns X1..X23; map to the original column names via variable metadata.
    names = dict(zip(ds.variables["name"], ds.variables["description"]))
    rename = {k: v for k, v in names.items() if k in df.columns and isinstance(v, str)}
    df = df.rename(columns=rename)
    df.to_parquet(target, index=False)
    print(f"[download] UCI saved: {target} shape={df.shape} cols={list(df.columns)}")
    return target


if __name__ == "__main__":
    download_lending_club()
    download_uci()
