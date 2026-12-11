"""MVP closed loop: document stream -> unconditional consolidation -> CR/RR.

Usage (from repo root):
    python scripts/train_consolidate.py --config configs/base.yaml

Quick smoke test (small model):
    python scripts/train_consolidate.py --model Qwen/Qwen2.5-1.5B-Instruct --num-docs 4

What it does, per document in the stream:
    1. Generate prospective queries + teacher answers (rehearsal) from the frozen base model.
    2. Distill them into a single growing LoRA adapter on FFN modules (context-to-memory distillation).
    3. Evaluate, without the document in context:
         - CR_i : consolidation rate on the current document (Cortex eq.3)
         - RR_i : retention rate on a common-sense probe (Cortex eq.3)
         - prior_acc_i : mean accuracy on previously consolidated documents (forgetting check)
    and write a CSV + console table.

This is the "always consolidate" baseline (Phase 0). Phases 1-3 add segmentation,
an event memory, and a scheduler that decides *which* docs to consolidate.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys

import numpy as np
import torch

# Make the repo root importable when run as `python scripts/...`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ears.config import Config  # noqa: E402
from ears.data.document_stream import build_stream, get_general_probe  # noqa: E402
from ears.consolidation import (  # noqa: E402
    Distiller,
    build_rehearsal_examples,
    generate_answer,
    set_pad_token,
)
from ears.eval import score_qa, consolidation_rate, retention_rate  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EARS MVP: unconditional consolidation -> CR/RR")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--model", default=None, help="override model name_or_path")
    p.add_argument("--num-docs", type=int, default=None, help="override number of documents")
    p.add_argument("--output-dir", default=None, help="override output dir")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(cfg: Config):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if cfg.model.dtype == "bf16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name_or_path, trust_remote_code=True)
    set_pad_token(tokenizer)

    kwargs = {"torch_dtype": dtype}
    if cfg.model.attn_implementation:
        kwargs["attn_implementation"] = cfg.model.attn_implementation

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name_or_path, trust_remote_code=True, **kwargs
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def accuracy(model, tokenizer, qa_pairs, context=None, cfg=None) -> float:
    """Accuracy over (q, a) pairs, optionally with a document in context."""
    max_new = cfg.eval.max_new_tokens if cfg else 64
    do_sample = cfg.eval.do_sample if cfg else False

    def answer(q: str) -> str:
        return generate_answer(
            model, tokenizer, q, context=context,
            max_new_tokens=max_new, do_sample=do_sample,
        )

    return score_qa(answer, qa_pairs)


def main() -> None:
    args = parse_args()
    cfg = Config.from_yaml(args.config)
    if args.model:
        cfg.model.name_or_path = args.model
    if args.num_docs is not None:
        cfg.data.num_documents = args.num_docs
    if args.output_dir:
        cfg.output_dir = args.output_dir

    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    print(f"[1/4] loading model {cfg.model.name_or_path} ({cfg.model.dtype}) ...")
    model, tokenizer = load_model(cfg)

    docs = build_stream(cfg.data.num_documents)
    probe = get_general_probe() if cfg.eval.general_probe else []
    print(f"[2/4] {len(docs)} documents, {len(probe)} probe questions")

    # ---- baseline (frozen base model) ----
    print("[3/4] baseline: per-doc context gap ...")
    with_ctx, without_ctx = [], []
    for d in docs:
        with_ctx.append(accuracy(model, tokenizer, d.qa_pairs, context=d.text, cfg=cfg))
        without_ctx.append(accuracy(model, tokenizer, d.qa_pairs, cfg=cfg))
    base_probe = accuracy(model, tokenizer, probe, cfg=cfg) if probe else 1.0

    # ---- sequential consolidation ----
    print("[4/4] sequential consolidation ...")
    distiller = Distiller(model, tokenizer, cfg.consolidation)

    rows = []
    for i, d in enumerate(docs):
        examples = build_rehearsal_examples(
            model, tokenizer, d.text, cfg.data.num_prospective_queries
        )
        triples = [(d.text, q, a) for q, a in examples]
        loss = distiller.distill(
            triples,
            epochs=cfg.consolidation.epochs,
            grad_accum=cfg.consolidation.grad_accum,
        )

        after = accuracy(distiller.student, tokenizer, d.qa_pairs, cfg=cfg)
        cr = consolidation_rate(without_ctx[i], with_ctx[i], after)

        probe_acc = accuracy(distiller.student, tokenizer, probe, cfg=cfg) if probe else 1.0
        rr = retention_rate(base_probe, probe_acc)

        prior = [accuracy(distiller.student, tokenizer, docs[j].qa_pairs, cfg=cfg) for j in range(i)]
        prior_acc = float(np.mean(prior)) if prior else float("nan")

        row = {
            "step": i + 1,
            "doc": d.doc_id,
            "loss": round(loss, 4),
            "with_ctx": round(with_ctx[i], 3),
            "without_ctx": round(without_ctx[i], 3),
            "after": round(after, 3),
            "CR": round(cr, 3),
            "RR": round(rr, 3),
            "prior_acc": round(prior_acc, 3) if prior else "",
        }
        rows.append(row)
        print(
            f"  [{i+1:>2}/{len(docs)}] {d.doc_id:<4} loss={loss:.3f} "
            f"with={with_ctx[i]:.2f} before={without_ctx[i]:.2f} after={after:.2f} "
            f"CR={cr:.2f} RR={rr:.2f} prior_acc={row['prior_acc']}"
        )

    # ---- save ----
    csv_path = os.path.join(cfg.output_dir, "consolidation_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    adapter_dir = os.path.join(cfg.output_dir, "adapter")
    os.makedirs(adapter_dir, exist_ok=True)
    distiller.student.save_pretrained(adapter_dir)

    print("\n=== summary ===")
    print(f"mean CR  : {np.mean([r['CR'] for r in rows]):.3f}")
    print(f"final RR : {rows[-1]['RR']:.3f}")
    print(f"results  : {csv_path}")
    print(f"adapter  : {adapter_dir}")


if __name__ == "__main__":
    main()
