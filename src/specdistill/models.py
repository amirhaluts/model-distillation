"""Model / tokenizer loading. `tiny-random:<seed>` builds a tiny randomly
initialised Qwen3 on the real tokenizer, for CPU smoke tests."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name: str, tokenizer, dtype: str = "bfloat16", device: str | None = None):
    device = device or default_device()
    if name.startswith("tiny-random"):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        seed = int(name.split(":")[1]) if ":" in name else 0
        torch.manual_seed(seed)
        cfg = Qwen3Config(
            vocab_size=len(tokenizer),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=4096,
            tie_word_embeddings=False,  # tied random weights make argmax = input token for any seed
        )
        model = Qwen3ForCausalLM(cfg).to(torch.float32)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=DTYPES[dtype])
    model.to(device)
    model.eval()
    return model


def check_same_vocab(teacher, student) -> None:
    vt = teacher.get_output_embeddings().weight.shape[0]
    vs = student.get_output_embeddings().weight.shape[0]
    if vt != vs:
        raise ValueError(
            f"teacher/student output vocab differs ({vt} vs {vs}); speculative decoding and "
            "logit distillation need a shared vocabulary"
        )
