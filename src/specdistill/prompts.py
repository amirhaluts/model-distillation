"""Prompt builders. Each task mimics one kind of traffic a patent-drafting
service would send to the large model (the "domain traffic")."""

from __future__ import annotations


def _head_words(text: str, n_words: int) -> str:
    return " ".join(text.split()[:n_words])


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
    """Control task with the same shape as continue_description, general domain."""
    return (
        "Continue the following text in the same style. Output only the continuation.\n\n"
        + _head_words(w["text"], n_words)
    )


PATENT_TASKS = {
    "claims_from_abstract": claims_from_abstract,
    "continue_description": continue_description,
}
CONTROL_TASKS = {"continue_wikipedia": continue_wikipedia}


def to_chat_ids(tokenizer, user_text: str) -> list[int]:
    """Apply the chat template; for Qwen3 we disable the thinking block so the
    response is the drafted text itself."""
    messages = [{"role": "user", "content": user_text}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]
