"""Loading the 4-bit base model, tokenizer and LoRA adapter."""

import contextlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .compat import dtype_kwarg

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def compute_dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_tokenizer(name: str = DEFAULT_MODEL):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_4bit_model(name: str = DEFAULT_MODEL):
    """Base model quantized to 4-bit NF4 (the QLoRA setup)."""
    dt = compute_dtype()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dt,
    )
    return AutoModelForCausalLM.from_pretrained(
        name,
        quantization_config=bnb,
        device_map="auto",
        attn_implementation="sdpa",
        **dtype_kwarg(dt),
    )


def attach_adapter(model, adapter_path: str):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter_path)
    print(f"[model] loaded adapter {adapter_path}")
    return model


def load_model_and_tokenizer(name: str = DEFAULT_MODEL, adapter_path: str = None):
    tok = load_tokenizer(name)
    model = load_4bit_model(name)
    if adapter_path:
        model = attach_adapter(model, adapter_path)
    model.eval()
    return model, tok


def adapter_ctx(model, use_adapter: bool):
    """Context manager: run with the LoRA adapter on (fine-tuned) or off (base model)."""
    if not use_adapter and hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    return contextlib.nullcontext()
