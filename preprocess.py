# preprocess.py
# =====================================================================
# CYBERSECURITY NOTE:
# Feature engineering converts raw logs into ML-ready signals.
# High visit frequency, odd hours, and search spikes may indicate
# automated browsing, credential stuffing, or data exfiltration.
# =====================================================================

import pandas as pd
import numpy as np
import re
import os
import sys
from urllib.parse import urlparse

print("=" * 55)
print("   Feature Engineering & Preprocessing")
print("=" * 55)

# ── Load ────────────────────────────────────────────────────────────
if not os.path.exists("history.csv"):
    print("❌ history.csv not found. Run extract_history.py first.")
    sys.exit(1)

df = pd.read_csv("history.csv")
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
print(f"✅ Loaded {len(df)} rows. Columns: {list(df.columns)}")


# ── Detect datetime column ──────────────────────────────────────────
def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

time_col  = find_col(df, ["time", "visit_time", "timestamp", "datetime", "visit_datetime"])
date_col  = find_col(df, ["date", "visit_date", "day"])
title_col = find_col(df, ["title", "page_title", "page_name"])
url_col   = find_col(df, ["url", "link", "visited_url", "page_url"])

print(f"   time_col={time_col}, date_col={date_col}, title_col={title_col}, url_col={url_col}")


def build_datetime(df, date_col, time_col):
    if date_col and time_col:
        combined = df[date_col].astype(str) + " " + df[time_col].astype(str)
        return pd.to_datetime(combined, errors="coerce")
    elif time_col:
        return pd.to_datetime(df[time_col], errors="coerce")
    elif date_col:
        return pd.to_datetime(df[date_col], errors="coerce")
    else:
        print("⚠️  No time/date column found. Using sequential index as proxy.")
        return pd.to_datetime(pd.Series(range(len(df))), unit="s")

df["_datetime"] = build_datetime(df, date_col, time_col)
df = df.dropna(subset=["_datetime"]).sort_values("_datetime").reset_index(drop=True)
print(f"   After dropping invalid datetimes: {len(df)} rows")


# ── Hour of day ──────────────────────────────────────────────────────
df["hour_of_day"] = df["_datetime"].dt.hour


# ── Domain extraction ────────────────────────────────────────────────
def extract_domain(row):
    # Try URL first
    if url_col and pd.notna(row.get(url_col, None)):
        try:
            parsed = urlparse(str(row[url_col]))
            host = parsed.netloc.lower().replace("www.", "")
            if host:
                return host.split(".")[0]  # e.g. google, youtube
        except Exception:
            pass
    # Fallback: title heuristics
    if title_col and pd.notna(row.get(title_col, None)):
        title = str(row[title_col]).lower()
        # Try "Site - Google" or "Page | YouTube" patterns
        for sep in [" - ", " | ", " – ", " — "]:
            parts = title.split(sep)
            if len(parts) > 1:
                candidate = parts[-1].strip().split(".")[0]
                if 2 < len(candidate) < 25 and candidate.isalpha():
                    return candidate
        # Keyword match
        keywords = ["google", "youtube", "facebook", "twitter", "instagram",
                    "linkedin", "reddit", "github", "stackoverflow", "amazon",
                    "netflix", "chrome", "bing", "yahoo", "openai", "claude"]
        for kw in keywords:
            if kw in title:
                return kw
        # First word of title as last resort
        first = re.sub(r"[^a-z]", "", title.split()[0]) if title.split() else "unknown"
        return first if len(first) > 1 else "unknown"
    return "unknown"

df["domain"] = df.apply(extract_domain, axis=1)
df["domain"] = df["domain"].str.strip().replace("", "unknown").fillna("unknown")


# ── Time gap (seconds between consecutive visits) ────────────────────
df["time_gap"] = df["_datetime"].diff().dt.total_seconds().fillna(0).clip(lower=0)


# ── Visit frequency per domain ───────────────────────────────────────
freq_map = df["domain"].value_counts().to_dict()
df["visit_frequency"] = df["domain"].map(freq_map)


# ── Is search activity ───────────────────────────────────────────────
def is_search(row):
    if title_col and pd.notna(row.get(title_col, None)):
        title = str(row[title_col]).lower()
        if any(kw in title for kw in ["google search", "bing search", "search -",
                                       "search results", "yahoo search", "duckduckgo"]):
            return 1
    if url_col and pd.notna(row.get(url_col, None)):
        url = str(row[url_col]).lower()
        if any(q in url for q in ["google.com/search", "bing.com/search",
                                   "search?q=", "query=", "duckduckgo.com/?q"]):
            return 1
    return 0

df["is_search_activity"] = df.apply(is_search, axis=1)


# ── Session burst detection ──────────────────────────────────────────
# Rapid visits < 5 sec apart = burst
df["is_burst"] = (df["time_gap"] < 5).astype(int)


# ── Night-time flag (11pm–5am) ───────────────────────────────────────
df["is_night"] = df["hour_of_day"].apply(lambda h: 1 if (h >= 23 or h < 5) else 0)


# ── Final feature set ────────────────────────────────────────────────
out_cols = ["domain", "hour_of_day", "time_gap", "visit_frequency",
            "is_search_activity", "is_burst", "is_night"]

if title_col:
    out_cols = [title_col] + out_cols
if url_col:
    out_cols = [url_col] + out_cols

out_cols = ["_datetime"] + [c for c in out_cols if c in df.columns or c in [title_col, url_col]]

final_df = df[[c for c in out_cols if c in df.columns]].copy()
final_df = final_df.rename(columns={"_datetime": "datetime"})

final_df.to_csv("processed_history.csv", index=False)
print(f"\n✅ Saved processed_history.csv with {len(final_df)} rows.")
print(f"   Columns: {list(final_df.columns)}")
print("\n✅ Step 2 Complete. Next → run: python train_model.py")