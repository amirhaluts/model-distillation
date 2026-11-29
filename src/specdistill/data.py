"""Corpus loading: HUPD patent applications and a general-domain control set.

HUPD (Harvard USPTO Patent Dataset, CC-BY-SA-4.0) ships one JSON file per
application inside tar archives. We read members straight from the archive
(never extract to disk), so no path in the archive can write anywhere.
"""

from __future__ import annotations

import hashlib
import json
import random
import tarfile
from pathlib import Path
from typing import Iterator

HUPD_REPO = "HUPD/hupd"
HUPD_SAMPLE_FILE = "data/sample-jan-2016.tar.gz"  # ~388 MB, Jan 2016 filings

FIELDS = {
    "application_number": "application_number",
    "title": "title",
    "abstract": "abstract",
    "claims": "claims",
    "description": "full_description",
    "cpc_label": "main_cpc_label",
    "filing_date": "filing_date",
    "decision": "decision",
}


def download_hupd_sample(cache_dir: str | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=HUPD_REPO, filename=HUPD_SAMPLE_FILE, repo_type="dataset", cache_dir=cache_dir
    )
    return Path(path)


def iter_hupd_tar(tar_path: Path) -> Iterator[dict]:
    """Stream patents out of a HUPD tar archive without extracting it."""
    with tarfile.open(tar_path, mode="r|*") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            try:
                raw = json.load(f)
            except json.JSONDecodeError:
                continue
            rec = {k: (raw.get(src) or "") for k, src in FIELDS.items()}
            if not rec["application_number"]:
                rec["application_number"] = Path(member.name).stem
            yield rec


def is_usable(rec: dict, min_chars: int = 400) -> bool:
    return all(len(rec.get(k, "")) >= min_chars for k in ("claims", "description")) and len(
        rec.get("abstract", "")
    ) >= 100


def split_of(key: str, eval_frac: float = 0.1) -> str:
    """Deterministic patent-level split, so a patent never lands in two splits."""
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "eval" if h < eval_frac else "train"


def load_patents(source: str, n: int, seed: int, split: str | None = "eval", **kw) -> list[dict]:
    """Return up to n usable patents (reservoir-sampled, reproducible)."""
    if source == "hupd_sample":
        it = iter_hupd_tar(download_hupd_sample(kw.get("cache_dir")))
    elif source.endswith(".jsonl"):
        it = (json.loads(line) for line in Path(source).read_text(encoding="utf-8").splitlines() if line.strip())
    else:
        raise ValueError(f"unknown patent source: {source}")

    rng = random.Random(seed)
    reservoir: list[dict] = []
    seen = 0
    for rec in it:
        if not is_usable(rec) or (split and split_of(rec["application_number"]) != split):
            continue
        seen += 1
        if len(reservoir) < n:
            reservoir.append(rec)
        else:
            j = rng.randrange(seen)
            if j < n:
                reservoir[j] = rec
    return reservoir


def load_control_wikitext(n: int, seed: int, min_chars: int = 1500) -> list[dict]:
    """General-domain control: Wikipedia articles from WikiText-103 (test + validation)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    lines: list[str] = []
    for split in ("test", "validation"):  # each has ~60 articles; together they cover n=100
        path = hf_hub_download(
            repo_id="Salesforce/wikitext",
            filename=f"wikitext-103-raw-v1/{split}-00000-of-00001.parquet",
            repo_type="dataset",
        )
        lines += pd.read_parquet(path)["text"].tolist()
    # Articles start with a " = Title = " line (single '=' on each side).
    articles, cur = [], []
    for line in lines:
        s = line.strip()
        if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
            if cur:
                articles.append(" ".join(cur))
            cur = []
        elif s and not s.startswith("="):
            cur.append(s)
    if cur:
        articles.append(" ".join(cur))
    articles = [a for a in articles if len(a) >= min_chars]
    rng = random.Random(seed)
    rng.shuffle(articles)
    return [{"id": f"wiki-{i}", "text": a} for i, a in enumerate(articles[:n])]
