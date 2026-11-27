"""Helpers that keep the code working on both transformers 4.x and 5.x."""

import inspect


def transformers_version():
    import transformers
    parts = []
    for p in transformers.__version__.split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


def dtype_kwarg(dtype) -> dict:
    """`dtype=` on transformers >= 4.56 (and 5.x), `torch_dtype=` on older versions."""
    return {"dtype": dtype} if transformers_version() >= (4, 56) else {"torch_dtype": dtype}


def make_training_args(**kwargs):
    """Build TrainingArguments, skipping arguments this transformers version
    doesn't accept (v5 removed e.g. `warmup_ratio`, `group_by_length`)."""
    import transformers
    from transformers import TrainingArguments

    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    # versions < 4.41 call it `evaluation_strategy`
    if ("eval_strategy" in kwargs and "eval_strategy" not in accepted
            and "evaluation_strategy" in accepted):
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    dropped = [k for k in kwargs if k not in accepted]
    for k in dropped:
        kwargs.pop(k)
    if dropped:
        print(f"[train] note: transformers {transformers.__version__} does not accept "
              f"{dropped}; skipped")
    return TrainingArguments(**kwargs)
