"""Generation + prospective rehearsal (Cortex §3.1).

Prospective rehearsal: instead of replaying *past* queries, the model anticipates
how a document will be used later — it generates "prospective queries" and then
generates context-conditioned answers as teacher targets. Evaluation queries are
never used to build rehearsal data.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

_PROSPECTIVE_INSTRUCTION = (
    "You are anticipating how the following document will be used later. "
    "Generate {n} concise, fact-based questions that the document answers, "
    "one per line, with no numbering and no extra commentary.\n\n"
    "Document:\n{doc}\n\nQuestions:"
)


def set_pad_token(tokenizer) -> None:
    """Qwen2/Llama3 have no pad token by default; use eos as pad for batching."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id


def generate_answer(
    model,
    tokenizer,
    question: str,
    context: Optional[str] = None,
    max_new_tokens: int = 64,
    do_sample: bool = False,
) -> str:
    """Answer a question, optionally with a source document in context."""
    if context is not None:
        prompt = f"Document:\n{context}\n\nQuestion: {question}\nAnswer:"
    else:
        prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def generate_prospective_queries(
    model,
    tokenizer,
    doc_text: str,
    n: int,
    max_new_tokens: int = 256,
) -> List[str]:
    prompt = _PROSPECTIVE_INSTRUCTION.format(n=n, doc=doc_text)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen = out[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen, skip_special_tokens=True).strip()
    queries = [q.strip("-•* ").strip() for q in text.split("\n") if q.strip()]
    return queries[:n]


def build_rehearsal_examples(
    model,
    tokenizer,
    doc_text: str,
    n_queries: int,
    max_new_tokens: int = 64,
) -> List[Tuple[str, str]]:
    """Return [(question, answer)] teacher-targeted rehearsal examples for a doc.

    Uses the *pre-update* model (passed as `model`) for both queries and answers,
    matching Cortex's rule that rehearsal does not touch held-out evaluation data.
    """
    queries = generate_prospective_queries(model, tokenizer, doc_text, n_queries)
    examples = [
        (q, generate_answer(model, tokenizer, q, context=doc_text, max_new_tokens=max_new_tokens))
        for q in queries
    ]
    return examples
