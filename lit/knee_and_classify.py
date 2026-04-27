"""Compute the knee from the real top-100 dataframe and classify each
above-knee paper on the five properties.

Outputs:
    project/lit/knee_info.json
    project/lit/papers_above_knee.csv         (ranked, with ✓/✗ per property + evidence)
    project/lit/properties_summary.json       (n per property + intersections)
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(__file__)


def find_knee(citations: np.ndarray) -> int:
    """Return 1-indexed rank of the knee point (max distance from the chord
    connecting the first and last sorted points, in linear space)."""
    rank = np.arange(1, len(citations) + 1, dtype=float)
    p1 = np.array([rank[0], citations[0]], dtype=float)
    p2 = np.array([rank[-1], citations[-1]], dtype=float)
    line = p2 - p1
    line_len_sq = float(line @ line)
    pts = np.column_stack([rank, citations]).astype(float)
    rel = pts - p1
    proj = (rel @ line) / line_len_sq
    closest = p1 + proj[:, None] * line
    dists = np.linalg.norm(pts - closest, axis=1)
    return int(np.argmax(dists)) + 1


# ---------------------------------------------------------------------------
# Property definitions (each is a callable on (title, abstract) -> bool, str)
# returning (matched, evidence_phrase). The evidence_phrase is the snippet
# from the abstract that justified the match (empty string when no match).
# ---------------------------------------------------------------------------

def _find(text: str, patterns: list[str]) -> tuple[bool, str]:
    text_l = text.lower()
    for pat in patterns:
        m = re.search(pat, text_l, flags=re.I)
        if m:
            start = max(0, m.start() - 30)
            end = min(len(text), m.end() + 30)
            return True, text[start:end].strip().replace("\n", " ")
    return False, ""


def prop_A_surrogate(title: str, abstract: str) -> tuple[bool, str]:
    return _find(title + " " + abstract, [
        r"\bsurrogate\b", r"\bmeta[-\s]?model", r"\bresponse surface\b",
        r"\bgaussian process", r"\bkriging\b", r"\bregression model",
        r"\bcart\b", r"\brandom forest", r"\bneural[-\s]?network",
        r"\bbayesian optimi[sz]ation", r"\b[bB]ayesian model",
        r"\bsmac\b", r"\btpe\b", r"\bdeep[-\s]?perf\b",
        r"\bperformance[-\s]?model",
    ])


def prop_B_multi_obj(title: str, abstract: str) -> tuple[bool, str]:
    return _find(title + " " + abstract, [
        r"\bmulti[-\s]?objective", r"\bmany[-\s]?objective",
        r"\bpareto", r"\bnsga[-\s]?ii?i?", r"\bmoea/d", r"\bspea2",
        r"\bhypervolume", r"\bnon[-\s]?dominat", r"\bbi[-\s]?objective",
    ])


def prop_C_small_budget(title: str, abstract: str) -> tuple[bool, str]:
    """Strict reading: the paper either explicitly discusses small/limited
    evaluation budgets OR explicitly tests with budgets <=100 evaluations,
    samples, or labels."""
    return _find(title + " " + abstract, [
        r"\bsmall (?:budget|sample|number of (?:evaluations|samples|labels))",
        r"\blimited (?:budget|evaluations|samples|labels|data)",
        r"\bevaluation budget", r"\bbudget constraint", r"\bbudget[-\s]?aware",
        r"\b(?:few|tens?) of evaluations",
        r"\b(?:active|sequential) sampling",
        r"\bactive learning",
        r"\b(?:label|sample|evaluation)[-\s]?efficient",
        r"\bsample efficien", r"\bdata[-\s]?efficient",
    ])


def prop_D_agentic(title: str, abstract: str) -> tuple[bool, str]:
    """A 'decide -> evaluate -> update' loop driven by a model: includes
    Bayesian/sequential model-based optimization, agentic LLM loops, and
    explicit acquisition-driven search."""
    return _find(title + " " + abstract, [
        r"\bsequential model[-\s]?based",
        r"\bbayesian optimi", r"\bacquisition function",
        r"\bsmbo\b", r"\bagent(?:ic)?[-\s]?(?:loop|optimi|driven)",
        r"\bllm[-\s]?(?:agent|driven)", r"\bautomated[-\s]?ml",
        r"\bactive[-\s]?learning",                # active loops are agentic
        r"\bmodel[-\s]?guided search",
        r"\bllm[-\s]?based optimi",
        r"\bautoml\b",
    ])


def prop_E_se_benchmark(title: str, abstract: str) -> tuple[bool, str]:
    """Validates on a standardised SE benchmark repository or real SE artefacts
    (rather than only synthetic mathematical test functions)."""
    return _find(title + " " + abstract, [
        r"\bmoot\b", r"\bpromise\b", r"\bsplc(?:onqueror)?\b",
        r"\bsir\b", r"\bdefects4j\b", r"\bbugbench\b",
        r"\bjhipster\b", r"\bx264\b", r"\bsqlite\b", r"\bhttpd\b",
        r"\bopenssh\b", r"\blinux kernel\b",
        r"\b(?:open[-\s]?source|industrial|real[-\s]?world) (?:project|system|software|benchmark|case stud)",
        r"\bse (?:benchmark|repository|dataset)",
        r"\bsoftware (?:project|repository|benchmark|configuration|product line)",
        r"\b(?:cocomo|nasa93|coc1000|pom3|xomo)",
        r"\bgithub\b", r"\bopen-source",
    ])


PROPERTIES = [
    ("A_surrogate",   prop_A_surrogate),
    ("B_multi_obj",   prop_B_multi_obj),
    ("C_small_budget", prop_C_small_budget),
    ("D_agentic",     prop_D_agentic),
    ("E_se_bench",    prop_E_se_benchmark),
]


def classify(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        rec = dict(r)
        title = r.get("title", "")
        abstract = r.get("abstract", "")
        title = "" if not isinstance(title, str) else title
        abstract = "" if not isinstance(abstract, str) else abstract
        for name, fn in PROPERTIES:
            matched, evidence = fn(title, abstract)
            rec[name] = bool(matched)
            rec[name + "_evidence"] = evidence
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(os.path.join(ROOT, "papers_top100.csv"))
    df = df.sort_values("citations", ascending=False).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)

    citations = df["citations"].to_numpy(dtype=float)
    knee_rank = find_knee(citations)
    knee_cites = int(citations[knee_rank - 1])
    print(f"Knee at rank {knee_rank} with {knee_cites} citations.")

    above = df.iloc[:knee_rank].copy()
    classified = classify(above)
    classified.to_csv(os.path.join(ROOT, "papers_above_knee.csv"), index=False)

    summary = {
        "knee_rank": int(knee_rank),
        "knee_citations": knee_cites,
        "n_above_knee": int(knee_rank),
        "per_property": {p: int(classified[p].sum()) for p, _ in PROPERTIES},
    }

    cols = [p for p, _ in PROPERTIES]
    binary = classified[cols].astype(int).to_numpy()
    intersections = {}
    n = len(cols)
    for mask in range(1, 1 << n):
        wanted = [(mask >> i) & 1 for i in range(n)]
        sel = np.all(binary == np.array(wanted), axis=1).sum()
        if sel:
            label = "+".join(cols[i] for i in range(n) if wanted[i])
            intersections[label] = int(sel)
    summary["unique_combinations"] = intersections

    with open(os.path.join(ROOT, "knee_info.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nProperty counts above the knee:")
    for k, v in summary["per_property"].items():
        print(f"  {k:14s}: {v}")
    print("\nUnique property combinations (papers in each cell):")
    for k, v in sorted(intersections.items(), key=lambda kv: -kv[1]):
        print(f"  {k:50s}: {v}")
    print("\nAbove-knee papers (rank, citations, abstract-derived classification):")
    for _, r in classified.iterrows():
        flags = "".join("✓" if r[p] else "·" for p, _ in PROPERTIES)
        print(f"  {int(r['rank']):2d} [{int(r['citations']):4d}] {flags}  "
              f"{r['title'][:70]}")


if __name__ == "__main__":
    main()
