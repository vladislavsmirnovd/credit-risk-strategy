"""Shared helpers: config loading, paths, DuckDB SQL execution, seeding."""
from __future__ import annotations

import random
from pathlib import Path

import duckdb
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | str = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


CFG = load_config()
RANDOM_SEED: int = CFG["random_seed"]


def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def path(key: str) -> Path:
    """Absolute path for a key under config `paths`; creates dirs for *_dir keys."""
    p = ROOT / CFG["paths"][key]
    if key.endswith("_dir"):
        p.mkdir(parents=True, exist_ok=True)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


def figures_dir() -> Path:
    return path("figures_dir")


def tables_dir() -> Path:
    return path("tables_dir")


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=8")
    return con


def render_sql(name: str, **params) -> str:
    """Read sql/<name> and substitute {placeholders} with params."""
    text = (path("sql_dir") / name).read_text()
    return text.format(**params) if params else text


def run_sql(con: duckdb.DuckDBPyConnection, name: str, **params):
    """Execute a SQL file (may contain several statements); return the last result."""
    return con.execute(render_sql(name, **params))


def sql_list(values) -> str:
    """Python list -> SQL list literal of strings."""
    return ", ".join("'" + str(v).replace("'", "''") + "'" for v in values)


def loans_parquet() -> str:
    return str(path("loans_parquet"))
