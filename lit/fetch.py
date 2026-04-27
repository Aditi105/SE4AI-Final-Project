"""Pull papers from Semantic Scholar + OpenAlex for the four queries used in
our literature analysis, filter to SE venues since 2015, and produce a single
deduplicated, citation-ranked CSV of (up to) 100 papers.

Outputs:
    project/lit/raw_semantic_scholar.json
    project/lit/raw_openalex.json
    project/lit/papers_top100.csv
    project/lit/papers_above_knee.csv
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from typing import Any

import pandas as pd

ROOT = os.path.dirname(__file__)

QUERIES = [
    # The four "primary" queries from the Mar-30 submission.
    '"multi-objective optimization" "software engineering" "surrogate" "budget"',
    '"search-based software engineering" "multi-objective" "evaluation budget"',
    '"configuration tuning" "surrogate" "small budget" "software"',
    '"active learning" "multi-objective" "software engineering" "Pareto"',
    # Five auxiliary queries to broaden coverage while staying on-topic.
    '"search-based software engineering" "multi-objective"',
    '"configuration tuning" software "performance"',
    '"hyperparameter optimization" "software"',
    '"multi-objective" software "evolutionary" "configuration"',
    '"software" "Pareto" "surrogate model"',
]

# Tokens we look for inside the venue string. Lower-cased substring match.
SE_VENUE_TOKENS = [
    "icse", "fse", "esec", "tse", "transactions on software engineering",
    "tosem", "ase", "msr", "mining software repositories",
    "empirical software engineering", "empir softw eng",
    "information and software technology", "softw. technol", "infsof",
    "automated software engineering", "icst", "issta", "icpc",
    "engineering of software-intensive", "software product line",
    "software quality journal", "icse-companion",
    "international conference on software engineering",
    "foundations of software engineering", "joint european software",
    "international symposium on software testing",
    "international conference on software analysis",
    "international symposium on empirical software engineering",
    "international workshop on search-based software engineering", "ssbse",
    "international conference on software maintenance", "icsme",
    "international symposium on the foundations of software engineering",
    "international conference on automated software engineering",
    "international symposium on software reliability engineering", "issre",
]


def _http_get_json(url: str, retries: int = 5, sleep: float = 3.0) -> Any:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "lit-survey-bot/0.1 (mailto:areddy5@ncsu.edu)"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except Exception as e:
            last_exc = e
            time.sleep(sleep * (1.6 ** attempt))   # exponential backoff
    raise RuntimeError(f"GET {url} failed after {retries} retries") from last_exc


# ---------------------------------------------------------------------------
# Semantic Scholar
# ---------------------------------------------------------------------------

def fetch_semantic_scholar(query: str, total: int = 200) -> list[dict]:
    """Returns up to ``total`` papers from S2 for ``query`` (paginated)."""
    fields = ("title,year,authors,citationCount,venue,publicationVenue,"
              "abstract,externalIds")
    out: list[dict] = []
    offset = 0
    page = 100
    while len(out) < total:
        url = (
            "https://api.semanticscholar.org/graph/v1/paper/search"
            f"?query={urllib.parse.quote_plus(query)}"
            f"&limit={page}&offset={offset}"
            f"&fields={fields}"
            "&year=2015-"
        )
        try:
            data = _http_get_json(url)
        except Exception as e:
            print(f"  S2 error (offset={offset}) for '{query[:40]}...': {e}")
            break
        batch = data.get("data", [])
        out.extend(batch)
        if len(batch) < page or "next" not in data:
            break
        offset = data["next"]
        time.sleep(2.0)
    return out


# ---------------------------------------------------------------------------
# OpenAlex
# ---------------------------------------------------------------------------

def fetch_openalex(query: str, total: int = 200) -> list[dict]:
    out: list[dict] = []
    page = 1
    per_page = 100
    while len(out) < total:
        url = (
            "https://api.openalex.org/works"
            f"?search={urllib.parse.quote_plus(query)}"
            f"&per-page={per_page}&page={page}"
            "&filter=publication_year:2015-2026,type:article"
        )
        try:
            data = _http_get_json(url)
        except Exception as e:
            print(f"  OpenAlex error (page={page}) for '{query[:40]}...': {e}")
            break
        batch = data.get("results", [])
        out.extend(batch)
        if len(batch) < per_page:
            break
        page += 1
        time.sleep(1.5)
    return out[:total]


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

_VENUE_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in SE_VENUE_TOKENS) + r")\b"
)


def _is_se_venue(venue: str) -> bool:
    if not venue:
        return False
    return bool(_VENUE_RE.search(venue.lower()))


def normalise_s2(p: dict) -> dict | None:
    venue = (p.get("publicationVenue") or {}).get("name") or p.get("venue") or ""
    if not _is_se_venue(venue):
        return None
    title = (p.get("title") or "").strip()
    if not title:
        return None
    year = p.get("year")
    if not year or year < 2015:
        return None
    cites = int(p.get("citationCount") or 0)
    authors = p.get("authors") or []
    auth_str = ", ".join(a.get("name", "") for a in authors[:6])
    abstract = (p.get("abstract") or "").strip()
    doi = (p.get("externalIds") or {}).get("DOI", "")
    return {
        "title": title,
        "authors": auth_str,
        "year": int(year),
        "venue": venue,
        "citations": cites,
        "abstract": abstract,
        "doi": doi,
        "source": "s2",
    }


def normalise_openalex(p: dict) -> dict | None:
    primary = p.get("primary_location") or {}
    src = primary.get("source") or {}
    venue = src.get("display_name") or ""
    if not _is_se_venue(venue):
        return None
    title = (p.get("title") or "").strip()
    if not title:
        return None
    year = p.get("publication_year")
    if not year or year < 2015:
        return None
    cites = int(p.get("cited_by_count") or 0)
    authors_raw = p.get("authorships") or []
    auth_str = ", ".join((a.get("author") or {}).get("display_name", "")
                         for a in authors_raw[:6])
    abstract = ""
    abs_idx = p.get("abstract_inverted_index")
    if abs_idx:
        words: list[tuple[int, str]] = []
        for w, positions in abs_idx.items():
            for pos in positions:
                words.append((pos, w))
        abstract = " ".join(w for _, w in sorted(words))
    doi = (p.get("doi") or "").replace("https://doi.org/", "")
    return {
        "title": title,
        "authors": auth_str,
        "year": int(year),
        "venue": venue,
        "citations": cites,
        "abstract": abstract,
        "doi": doi,
        "source": "openalex",
    }


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", t.lower())


def merge(records: list[dict]) -> list[dict]:
    """Dedupe by normalized title, keeping the highest-citation entry."""
    out: dict[str, dict] = {}
    for r in records:
        key = _norm_title(r["title"])
        if not key:
            continue
        if key not in out or r["citations"] > out[key]["citations"]:
            # prefer the version that has an abstract
            cur = out.get(key)
            if cur and cur.get("abstract") and not r.get("abstract"):
                r = {**r, "abstract": cur["abstract"]}
            out[key] = r
    return list(out.values())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(ROOT, exist_ok=True)
    all_records: list[dict] = []
    s2_raw, oa_raw = [], []

    for q in QUERIES:
        print(f"\nQuery: {q}")
        s2 = fetch_semantic_scholar(q, total=200)
        s2_raw.append({"query": q, "n": len(s2), "results": s2})
        kept = 0
        for p in s2:
            n = normalise_s2(p)
            if n:
                all_records.append(n); kept += 1
        print(f"  S2: {len(s2)} raw / {kept} after SE+2015 filter")
        time.sleep(2.5)

        oa = fetch_openalex(q, total=200)
        oa_raw.append({"query": q, "n": len(oa), "results": oa})
        kept = 0
        for p in oa:
            n = normalise_openalex(p)
            if n:
                all_records.append(n); kept += 1
        print(f"  OpenAlex: {len(oa)} raw / {kept} after SE+2015 filter")
        time.sleep(1.5)

    print(f"\nTotal SE records (pre-dedup): {len(all_records)}")
    merged = merge(all_records)
    print(f"After dedup by normalized title: {len(merged)}")

    merged.sort(key=lambda r: r["citations"], reverse=True)
    top100 = merged[:100]
    print(f"Keeping top {len(top100)} by citations.")

    df = pd.DataFrame(top100)
    df.insert(0, "rank", range(1, len(df) + 1))
    df.to_csv(os.path.join(ROOT, "papers_top100.csv"), index=False)

    with open(os.path.join(ROOT, "raw_semantic_scholar.json"), "w") as f:
        json.dump(s2_raw, f, indent=2)
    with open(os.path.join(ROOT, "raw_openalex.json"), "w") as f:
        json.dump(oa_raw, f, indent=2)

    print("\nTop 20 by citations:")
    for _, row in df.head(20).iterrows():
        print(f"  {row['rank']:3d}. [{row['citations']:5d}] "
              f"{row['title'][:80]}  ({row['year']}, {row['venue'][:30]})")


if __name__ == "__main__":
    main()
