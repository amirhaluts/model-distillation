"""Model / tokenizer loading. `tiny-random:<seed>` builds a tiny randomly
initialised Qwen3 on the real tokenizer, for CPU smoke tests."""

from __future__ import annotations

from pathlib import Path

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
        model = Qwen3ForCausalLM(cfg).to(torch.float32).to(device)
    else:
        # device_map loads weights straight onto the GPU instead of staging a full copy in CPU RAM
        kw = {"device_map": device} if device.startswith("cuda") else {}
        model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPES[dtype], **kw)
        model.to(device)
    model.eval()
    return model


def weights_bytes(name: str) -> int:
    """Size of a Hub model's safetensors weights (0 for tiny-random test models)."""
    if name.startswith("tiny-random"):
        return 0
    if Path(name).is_dir():  # a locally saved (trained) model
        return sum(f.stat().st_size for f in Path(name).glob("*.safetensors"))
    from huggingface_hub import HfApi

    info = HfApi().model_info(name, files_metadata=True)
    return sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))


def require_gpu_memory(names: list[str], headroom_gb: float = 2.5) -> None:
    """Fail fast, before any download, if the GPU cannot hold these models."""
    if not torch.cuda.is_available():
        return
    need = sum(weights_bytes(n) for n in names) / 2**30 + headroom_gb
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    gpu = torch.cuda.get_device_name(0)
    if total < need:
        raise SystemExit(
            f"GPU {gpu} has {total:.1f} GiB but {' + '.join(names)} needs about {need:.1f} GiB "
            f"(weights + {headroom_gb} GiB working memory). In Colab use Runtime -> Change runtime "
            "type -> L4 GPU (or A100)."
        )
    print(f"[gpu] {gpu}: {total:.1f} GiB, need ~{need:.1f} GiB, ok")


def check_same_vocab(teacher, student) -> None:
    vt = teacher.get_output_embeddings().weight.shape[0]
    vs = student.get_output_embeddings().weight.shape[0]
    if vt != vs:
        raise ValueError(
            f"teacher/student output vocab differs ({vt} vs {vs}); speculative decoding and "
            "logit distillation need a shared vocabulary"
        )
