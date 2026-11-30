"""Tasks: each turns a corpus into prompts that mimic one kind of traffic a
service would send to the large model. Configs list tasks by name."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from . import data as D


def _head_words(text: str, n_words: int) -> str:
    """First n words, keeping the original whitespace (newlines, speaker turns)."""
    m = list(re.finditer(r"\S+", text))
    return text if len(m) <= n_words else text[: m[n_words - 1].end()]


# ------------------------------------------------------------------ prompt text
def claims_from_abstract(p: dict) -> str:
    return (
        "Draft a set of patent claims for the following invention. Start with an "
        "independent claim, followed by dependent claims.\n\n"
        f"Title: {p['title'].strip()}\n\nAbstract: {p['abstract'].strip()}"
    )


def continue_description(p: dict, n_words: int = 300) -> str:
    return (
        "Continue the following patent description in the same style. Output only "
        "the continuation.\n\n" + _head_words(p["description"], n_words)
    )


def continue_wikipedia(w: dict, n_words: int = 300) -> str:
    return (
        "Continue the following text in the same style. Output only the continuation.\n\n"
        + _head_words(w["text"], n_words)
    )


def answer_instruction(r: dict, n_words: int = 300) -> str:
    """A general-domain chat request (Dolly): the instruction, plus its context passage if any
    (cut to n_words, like the other tasks' excerpts; a few Dolly contexts run to 2,500 words)."""
    return r["instruction"] + ("\n\n" + _head_words(r["context"], n_words) if r.get("context") else "")


def continue_wikipedia_he(w: dict, n_words: int = 250) -> str:
    return "המשך את הטקסט הבא באותו סגנון. כתוב רק את ההמשך.\n\n" + _head_words(w["text"], n_words)


def continue_knesset(k: dict, n_words: int = 250) -> str:
    return (
        "להלן קטע מפרוטוקול של ישיבת מליאת הכנסת. המשך את הפרוטוקול באותו סגנון "
        "ובאותו מבנה (שם הדובר ואחריו דבריו). כתוב רק את ההמשך.\n\n" + _head_words(k["text"], n_words)
    )


# ---------------------------------------------------------------- task registry
@dataclass(frozen=True)
class Task:
    domain: str
    load: Callable[[dict], list[dict]]  # data config -> records
    prompt: Callable[[dict], str]
    id_key: str = "id"
    meta: tuple[str, ...] = ()


@lru_cache(maxsize=4)
def _patents(source: str, n: int, seed: int, split):
    return tuple(D.load_patents(source, n=n, seed=seed, split=split))


def _load_patents(dc: dict) -> list[dict]:
    return list(_patents(dc.get("source", "hupd_sample"), dc["n_per_task"], dc["seed"], dc.get("split", "eval")))


def _load_wiki_he(dc: dict) -> list[dict]:
    shard = D.HE_WIKI_TRAIN_FILE if dc.get("split") == "train" else D.HE_WIKI_FILE
    return D.load_hebrew_wikipedia(dc["n_per_task"], dc["seed"], shard=shard)


def _load_knesset(dc: dict) -> list[dict]:
    if dc.get("split") != "train":
        return D.load_knesset_passages(dc["n_per_task"], dc["seed"])
    # training: skip every protocol used by the evaluation prompts (same loader, eval settings)
    ev = D.load_knesset_passages(dc.get("eval_n", 100), dc.get("eval_seed", 0))
    return D.load_knesset_passages(dc["n_per_task"], dc["seed"], exclude=frozenset(e["protocol"] for e in ev),
                                   per_protocol=dc.get("per_protocol", 4))


TASKS: dict[str, Task] = {
    "claims_from_abstract": Task("patent", _load_patents, claims_from_abstract, "application_number", ("cpc_label",)),
    "continue_description": Task("patent", _load_patents, continue_description, "application_number", ("cpc_label",)),
    "continue_wikipedia": Task("general-en", lambda dc: D.load_control_wikitext(
        dc["n_per_task"], dc["seed"], split=dc.get("split", "eval")), continue_wikipedia),
    "answer_instruction": Task("general-en", lambda dc: D.load_dolly(dc["n_per_task"], dc["seed"]),
                               answer_instruction, meta=("category",)),
    "continue_wikipedia_he": Task("general-he", _load_wiki_he, continue_wikipedia_he),
    "continue_knesset": Task("parliament-he", _load_knesset, continue_knesset),
}


def build_prompts(task_names: list[str], dc: dict) -> list[dict]:
    rows = []
    for name in task_names:
        task = TASKS[name]
        for rec in task.load(dc):
            rows.append({
                "id": f"{name}/{rec[task.id_key]}",
                "task": name,
                "domain": task.domain,
                "cpc": rec.get("cpc_label", ""),
                "prompt": task.prompt(rec),
            })
        print(f"[data] {name}: {sum(r['task'] == name for r in rows)} prompts")
    return rows


def to_chat_ids(tokenizer, user_text: str) -> list[int]:
    """Apply the chat template; for Qwen3 we disable the thinking block so the
    response is the drafted text itself."""
    messages = [{"role": "user", "content": user_text}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]
