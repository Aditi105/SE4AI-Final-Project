"""Try to fill missing abstracts by querying Semantic Scholar's
search-by-title endpoint for any above-knee paper whose abstract is empty."""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

import pandas as pd

ROOT = os.path.dirname(__file__)


def _decode_inverted(idx: dict) -> str:
    if not idx:
        return ""
    words = []
    for w, positions in idx.items():
        for pos in positions:
            words.append((pos, w))
    return " ".join(w for _, w in sorted(words))


def fetch_abstract(title: str) -> str:
    url = (
        "https://api.openalex.org/works"
        f"?search={urllib.parse.quote_plus(title)}&per-page=1"
    )
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "lit-bot/0.1 (mailto:areddy5@ncsu.edu)"}
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.load(r)
        results = data.get("results", [])
        if results:
            r0 = results[0]
            return _decode_inverted(r0.get("abstract_inverted_index") or {})
    except Exception as e:
        print(f"  fetch failed: {e}")
    return ""


def main() -> None:
    df = pd.read_csv(os.path.join(ROOT, "papers_top100.csv"))
    fills = 0
    for i, r in df.iterrows():
        abs_ = r.get("abstract")
        if isinstance(abs_, str) and len(abs_) >= 50:
            continue
        title = r["title"]
        print(f"Fetching abstract for: {title[:70]}")
        ab = fetch_abstract(title)
        if ab:
            df.at[i, "abstract"] = ab
            fills += 1
        time.sleep(2.5)
    print(f"\nFilled {fills} abstracts.")
    df.to_csv(os.path.join(ROOT, "papers_top100.csv"), index=False)


if __name__ == "__main__":
    main()
