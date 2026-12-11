"""Context-to-memory distillation (Cortex §3.3).

Teacher = frozen base model WITH the source document in context.
Student = base model + a trainable LoRA adapter on FFN modules, WITHOUT context.

Loss = KL(teacher || student) over the answer-prediction positions, plus optional
MSE on the last hidden state (a cheap proxy for Cortex's layer-wise post-FFN
alignment). Only the newly introduced (LoRA) parameters receive gradients.

MVP simplification: the teacher is always the *base* model (M0). The true Cortex
sequential setting uses M_{t-1} as the teacher and adds query replay; both are
flagged as TODO and are straightforward to add once this loop is verified.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from ..config import ConsolidationConfig


class Distiller:
    def __init__(self, base_model, tokenizer, cfg: ConsolidationConfig):
        self.base = base_model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = base_model.device

        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=cfg.ffn_target_modules,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.student = get_peft_model(base_model, lora_cfg)
        self.student.print_trainable_parameters()

        trainable = [p for p in self.student.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=cfg.lr)

    def _tokenize(self, doc: str, question: str, answer: str) -> Tuple[List[int], List[int], List[int]]:
        doc_ids = self.tokenizer(doc, add_special_tokens=False).input_ids
        q_ids = self.tokenizer(
            "\nQuestion: " + question + "\nAnswer:", add_special_tokens=False
        ).input_ids
        a_ids = self.tokenizer(answer, add_special_tokens=False).input_ids
        return doc_ids, q_ids, a_ids

    def _loss(self, doc: str, question: str, answer: str) -> torch.Tensor:
        doc_ids, q_ids, a_ids = self._tokenize(doc, question, answer)
        k = len(a_ids)
        if k == 0:
            return torch.tensor(0.0, device=self.device)

        teacher_ids = doc_ids + q_ids + a_ids
        student_ids = q_ids + a_ids

        # Position that predicts a_ids[j] is (answer_start - 1 + j); the "-1" is
        # the shared question token right before the answer in both sequences.
        teacher_start = len(doc_ids) + len(q_ids)
        student_start = len(q_ids)
        teacher_pos = [teacher_start - 1 + j for j in range(k)]
        student_pos = [student_start - 1 + j for j in range(k)]

        # Teacher: frozen base, i.e. LoRA disabled + no grad.
        self.student.disable_adapter()
        with torch.no_grad():
            t_out = self.student(
                input_ids=torch.tensor([teacher_ids], device=self.device),
                output_hidden_states=self.cfg.use_mse,
            )
        self.student.enable_adapter()

        s_out = self.student(
            input_ids=torch.tensor([student_ids], device=self.device),
            output_hidden_states=self.cfg.use_mse,
        )

        t_logits = t_out.logits[0]  # [L, V]
        s_logits = s_out.logits[0]  # [L, V]

        T = self.cfg.kl_temperature
        kl = 0.0
        for j in range(k):
            t_prob = torch.softmax(t_logits[teacher_pos[j]] / T, dim=-1)
            t_logp = torch.log_softmax(t_logits[teacher_pos[j]] / T, dim=-1)
            s_logp = torch.log_softmax(s_logits[student_pos[j]] / T, dim=-1)
            kl = kl + (t_prob * (t_logp - s_logp)).sum()
        kl = kl / k

        loss = kl
        if self.cfg.use_mse:
            t_h = t_out.hidden_states[-1][0]  # [L, d]
            s_h = s_out.hidden_states[-1][0]  # [L, d]
            mse = sum(
                F.mse_loss(s_h[student_pos[j]], t_h[teacher_pos[j]]) for j in range(k)
            ) / k
            loss = loss + self.cfg.mse_weight * mse

        return loss

    def distill(
        self,
        examples: List[Tuple[str, str, str]],
        epochs: int,
        grad_accum: int = 1,
    ) -> float:
        """Train LoRA on (doc, question, answer) triples. Returns mean loss."""
        self.student.train()
        self.optimizer.zero_grad()
        total = 0.0
        count = 0
        for _ in range(epochs):
            for doc, q, a in examples:
                loss = self._loss(doc, q, a)
                total += loss.item()
                (loss / grad_accum).backward()
                count += 1
                if count % grad_accum == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
        if count % grad_accum != 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
        return total / max(1, count)
