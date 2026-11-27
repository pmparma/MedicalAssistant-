"""Prompt formats shared by fine-tuning, evaluation and RAG.

The multiple-choice layout must stay identical between training and
evaluation: the LoRA adapter learned to answer exactly this format.
"""

from typing import List, Optional

LETTERS = ["A", "B", "C", "D"]

SYSTEM_PROMPT = (
    "You are a knowledgeable and careful medical expert. "
    "Answer medical questions accurately and explain your reasoning concisely."
)

RAG_SYSTEM_PROMPT = (
    SYSTEM_PROMPT + " You are given numbered reference passages. Base your answer on them "
    "when they are relevant and cite them like [1], [2]. If the references do not contain "
    "the answer, say so and answer from general medical knowledge, clearly flagged."
)


def format_question(question: str, options: List[str]) -> str:
    opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options))
    return (
        f"{question.strip()}\n\n{opts}\n\n"
        "Choose the single best option. Reply with 'Answer: <letter>' and then a brief explanation."
    )


def build_mcq_prompt(tokenizer, question: str, options: List[str],
                     context: Optional[str] = None) -> str:
    """Chat-formatted MCQ prompt, ending at the start of the assistant turn.
    With `context`, retrieved passages are placed before the question."""
    user = format_question(question, options)
    if context:
        user = (
            f"Relevant medical references:\n{context}\n\n"
            "Use the references if they help; otherwise rely on your own knowledge.\n\n" + user
        )
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_target(answer_letter: str, explanation: str) -> str:
    """Training target for the assistant turn."""
    explanation = (explanation or "").strip()
    text = f"Answer: {answer_letter}"
    if explanation:
        text += f"\nExplanation: {explanation}"
    return text


def build_free_prompt(tokenizer, question: str, context: Optional[str] = None) -> str:
    """Prompt for open-ended questions (used by `ask`)."""
    if context:
        messages = [{"role": "system", "content": RAG_SYSTEM_PROMPT},
                    {"role": "user", "content": f"References:\n{context}\n\nQuestion: {question}"}]
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
