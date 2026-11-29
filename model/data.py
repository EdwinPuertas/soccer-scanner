"""Convierte filas del caché en un DataFrame tipado y carga el pool de ligas."""
from __future__ import annotations

import numpy as np
import pandas as pd

from connectors.espn import read_cache

NUM = ["hg", "ag", "h_shots", "a_shots", "h_sot", "a_sot", "h_poss", "a_poss", "h_xg", "a_xg",
       "odds_home", "odds_draw", "odds_away"]


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    for c in NUM:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("completed", "valid_90", "neutral"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    for c in ("home_id", "away_id", "event_id", "league"):
        df[c] = df[c].astype(str)
    df["res"] = np.where(df["hg"] > df["ag"], 0, np.where(df["hg"] == df["ag"], 1, 2))
    df.loc[df["valid_90"] != 1, "res"] = -1
    return df.sort_values(["date", "event_id"]).reset_index(drop=True)


def played(df: pd.DataFrame) -> pd.DataFrame:
    """Partidos con resultado válido a 90 minutos (excluye prórroga/penales y suspendidos)."""
    return df[(df["valid_90"] == 1) & df["hg"].notna() & df["ag"].notna()]


def upcoming(df: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    return df[(df["completed"] == 0) & (df["state"] != "post") & (df["date"] >= now - pd.Timedelta(hours=3))
              & ~df["status_name"].isin(["STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED"])]


def load_pool(leagues: list[str], extra: dict[str, list[dict]] | None = None) -> pd.DataFrame:
    """Une los cachés de varias ligas (los IDs de equipo de ESPN son globales)."""
    frames = []
    for lg in leagues:
        rows = (extra or {}).get(lg)
        if rows is None:
            rows = list(read_cache(lg).values())
        if rows:
            frames.append(to_frame(rows))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).drop_duplicates("event_id", keep="last")
    return df.sort_values(["date", "event_id"]).reset_index(drop=True)
