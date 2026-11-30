"""Corpus loading: HUPD patent applications and a general-domain control set.

HUPD (Harvard USPTO Patent Dataset, CC-BY-SA-4.0) ships one JSON file per
application inside tar archives. We read members straight from the archive
(never extract to disk), so no path in the archive can write anywhere.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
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


WIKITEXT_EVAL_FILES = ("test-00000-of-00001", "validation-00000-of-00001")  # ~60 articles each
WIKITEXT_TRAIN_FILES = ("train-00000-of-00002",)  # WikiText's own train split: disjoint articles


def load_control_wikitext(n: int, seed: int, min_chars: int = 1500, split: str = "eval") -> list[dict]:
    """General-domain English: Wikipedia articles from WikiText-103. Evaluation uses the
    test + validation files; training uses WikiText's train split (no shared articles)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    files = WIKITEXT_TRAIN_FILES if split == "train" else WIKITEXT_EVAL_FILES
    prefix = "wikitrain" if split == "train" else "wiki"
    lines: list[str] = []
    for name in files:
        path = hf_hub_download(
            repo_id="Salesforce/wikitext",
            filename=f"wikitext-103-raw-v1/{name}.parquet",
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
    return [{"id": f"{prefix}-{i}", "text": a} for i, a in enumerate(articles[:n])]


DOLLY_REPO = "databricks/databricks-dolly-15k"  # CC-BY-SA-3.0, human-written instructions


def load_dolly(n: int, seed: int) -> list[dict]:
    """General-domain instructions (open QA, brainstorming, writing, summarization, ...),
    reproducibly sampled. Used only for training, so there is no eval split."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=DOLLY_REPO, filename="databricks-dolly-15k.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    recs = [{"id": f"dolly-{i}", "instruction": r["instruction"].strip(), "context": r.get("context", "").strip(),
             "category": r.get("category", "")} for i, r in enumerate(rows) if r["instruction"].strip()]
    rng = random.Random(seed)
    rng.shuffle(recs)
    return recs[:n]


# ------------------------------------------------------------------ Hebrew
HE_WIKI_REPO = "wikimedia/wikipedia"
HE_WIKI_FILE = "20231101.he/train-00003-of-00004.parquet"  # ~195 MB; evaluation shard
HE_WIKI_TRAIN_FILE = "20231101.he/train-00002-of-00004.parquet"  # disjoint articles for training

KNESSET_REPO = "HaifaCLGroup/KnessetCorpus"  # CC-BY-SA-4.0, University of Haifa
KNESSET_PLENARY_PREFIX = "protocols_sentences/plenary_protocols/data/"


def load_hebrew_wikipedia(n: int, seed: int, min_chars: int = 2000, shard: str = HE_WIKI_FILE) -> list[dict]:
    """Hebrew Wikipedia articles (one parquet shard), reproducibly sampled. Train and
    eval use different shards, so they never share an article."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=HE_WIKI_REPO, filename=shard, repo_type="dataset")
    df = pd.read_parquet(path, columns=["id", "title", "text"])
    df = df[df["text"].str.len() >= min_chars]
    df = df.sample(n=min(n, len(df)), random_state=seed)
    # drop MediaWiki magic words such as __NOTOC__ (Hebrew: __ללא_תוכן__) left on their own line
    magic = re.compile(r"(?m)^__\S+__[ \t]*(?:\r?\n|$)")
    return [{"id": f"hewiki-{r.id}", "title": r.title, "text": magic.sub("", r.text).strip()}
            for r in df.itertuples()]


def _knesset_turns(protocol: dict) -> list[tuple[str, str]]:
    """Group a protocol's ordered sentences into (speaker, text) turns."""
    turns: list[tuple[str, list[str]]] = []
    last = None
    for s in protocol.get("protocol_sentences", []):
        key = s.get("turn_num_in_protocol")
        text = (s.get("sentence_text") or "").strip()
        if not text:
            continue
        if key != last:
            turns.append((s.get("speaker_name") or "", [text]))
            last = key
        else:
            turns[-1][1].append(text)
    return [(spk, " ".join(ts)) for spk, ts in turns]


def load_knesset_passages(n: int, seed: int, min_words: int = 400, exclude: frozenset = frozenset(),
                          per_protocol: int = 1) -> list[dict]:
    """Passages of consecutive speaker turns from Knesset plenary protocols
    (.docx sources, non-OCR). `exclude` holds protocol names to skip (the eval set);
    `per_protocol` > 1 takes several non-overlapping windows from each protocol."""
    import bz2

    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(
        f for f in HfApi().list_repo_files(KNESSET_REPO, repo_type="dataset")
        if f.startswith(KNESSET_PLENARY_PREFIX) and f.endswith(".docx.jsonl.bz2")
    )
    rng = random.Random(seed)
    rng.shuffle(files)
    out: list[dict] = []
    for f in files:
        if len(out) >= n:
            break
        if Path(f).name.removesuffix(".jsonl.bz2") in exclude:
            continue
        path = hf_hub_download(repo_id=KNESSET_REPO, filename=f, repo_type="dataset")
        with bz2.open(path, "rt", encoding="utf-8") as fh:
            protocol = json.loads(fh.read())
        if str(protocol.get("is_ocr_output")).lower() == "true":
            continue
        turns = [t for t in _knesset_turns(protocol) if t[0] and len(t[1].split()) >= 5]
        if len(turns) < 10:
            continue
        name = protocol.get("protocol_name", Path(f).name)
        date = str(protocol.get("protocol_date", ""))[:10]
        if per_protocol == 1:
            starts = [rng.randrange(len(turns) // 2)]  # skip-ahead into the session, keep room after
        else:
            starts = list(range(0, len(turns), max(1, len(turns) // per_protocol)))[:per_protocol]
        used_until = -1
        for w, start in enumerate(starts):
            if start <= used_until or len(out) >= n:
                continue
            lines, words, end = [], 0, start
            for end in range(start, len(turns)):
                spk, text = turns[end]
                lines.append(f"{spk}:\n{text}")
                words += len(text.split())
                if words >= min_words:
                    break
            if words < min_words:
                continue
            used_until = end + 8  # leave room for the continuation the teacher writes
            suffix = "" if per_protocol == 1 else f"#{w}"
            out.append({"id": f"knesset-{name}{suffix}", "protocol": name, "date": date,
                        "text": "\n\n".join(lines)})
    return out
