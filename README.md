# EARS — Event-Aware Replay Scheduling

**Event-structured replay scheduling + parametric memory consolidation for continual learning in LLMs.**

Long-document / knowledge-stream setting: documents arrive one after another. A meta-controller
decides, **per event**, whether to *consolidate* it into parameters (Cortex-style distillation),
*abstract* it to a gist, *replay* it generatively, or *skip* it — to maximise downstream QA while
not forgetting earlier knowledge. The scheduler's state includes **event-boundary signals**
(surprise), which is the one thing neither Cortex (write-side, no scheduling) nor Spens et al.
(scheduling, but on raw episodes, no event structure) provides.

This repo is the **MVP**: the closed loop `document stream → unconditional FFN distillation → CR/RR`.
Phases 1–3 (segmentation, event memory, scheduler) are stubs and land next.

---

## Architecture

```
经验流(文档) ──► 事件切分(surprise) ──► 事件记忆库(raw + gist)      [Phase 1-2]
                                              │
                                              ▼
                                     ┌─ 调度器 / 元控制器 ─┐        [Phase 3]
                                     │  consolidate / gist │
                                     │  generate+replay /   │
                                     │  skip                │
                                     └─────────┬───────────┘
                                               ▼
                              巩固引擎 (Cortex 蒸馏 → FFN LoRA/structural)
                                               │
                                               ▼
                              醒着评估 CR / RR ──► reward 回给调度器
```

- **CR (Consolidation Rate)** — fraction of the context-induced gain recovered after the context is removed.
- **RR (Retention Rate)** — fraction of original non-target capability preserved.

---

## Related work & where EARS sits

| Paper | Venue | What it does | What EARS adds |
|---|---|---|---|
| [Modelling the control of offline processing with RL (Spens et al.)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d7e5870810331da5a8ac8bd16d42e074-Abstract-Conference.html) | NeurIPS 2025 | Meta-controller schedules sleep-phase replay / abstraction / generative-replay + Shapley data valuation | Applies scheduling to **LLM parametric consolidation** on **event-structured** memory |
| [Cortex: Consolidating Context into Parametric Memory](https://arxiv.org/abs/2610.20399) | arXiv 2026 | Prospective-query rehearsal + mergeable FFN low-rank/structural distillation; CR/RR | Adds a **scheduler** that decides *which* contexts to consolidate |
| [Language Models Need Sleep](https://arxiv.org/abs/2606.03979) | arXiv 2026 | Sleep stage + upward distillation to consolidate in-context knowledge | Event segmentation + **scheduling**, not a single consolidate-everything sleep |
| PEAM: Parametric Embodied Agent Memory | ACL 2026 | Parameter-resident skills, failure as first-class signal (Minecraft) | Meta-controller **scheduling** and event-boundary signals |
| EM-LLM (Human-inspired episodic memory for infinite-context LLMs) | ICLR 2025 | Surprise-based event segmentation; event KV memory | Uses surprise **as scheduler input**, not just storage |
| ES-Mem / CompassMem / HingeMem | arXiv 2026 | EST-based dialogue memory (boundary anchors / event graph / boundary triggers) | Moves event boundaries from *storage* to *consolidation scheduling* |
| MM-Mem (gist/verbatim, fuzzy-trace) | arXiv 2026 | Gist vs verbatim split + information bottleneck | Makes gist a **scheduled action**, not a fixed pipeline |
| APEX-EM / CER | EMNLP 2026 / ACL 2025 | Experience replay buffer for agents (non-parametric) | Parametric consolidation instead of retrieval-only replay |
| [MemAgent](https://arxiv.org/abs/2507.02259) | arXiv 2025 | RL memory agent for long docs (fixed-chunk, overwrite memory) | Semantic **event** boundaries + consolidated parameters |
| [LaMer (meta-RL for language agents)](https://arxiv.org/abs/2512.16848) | arXiv 2025 | Meta-RL induces explore→exploit in language agents | Meta-controller targets **memory consolidation**, not exploration |
| Li et al. 2026 / Guo et al. 2026 / Xia et al. 2026 | arXiv 2026 | Routing / isolated adapters / on-demand parametric expansion | Event-aware **scheduling** of which writes happen |

The contested claim (and the ablation that decides the paper): **event-boundary signals improve a
scheduler's sample efficiency / final CR-RR over a scheduler that only sees value/reward.**
Spens et al. already prioritises by learned *value*; EARS must show *boundary structure* adds
signal beyond value.

---

## Roadmap

- [x] **Phase 0 (this commit)** — document stream → unconditional FFN (LoRA) distillation → CR/RR.
- [ ] **Phase 1** — surprise-based event segmentation (`ears/segmentation/`), boundary strength `b_i`.
- [ ] **Phase 2** — event memory with raw + gist (`ears/memory/`).
- [ ] **Phase 3** — scheduler: rule-based first, then PPO (`ears/controller/`); sleep/wake loop.
- [ ] **Phase 4** — baselines (uniform / random / value-only / boundary) + boundary-randomization ablation.
- [ ] **Phase 5** — swap synthetic docs for a real corpus (NarrativeQA / LongBench); agent tasks (ALFWorld).

---

## Quickstart

```bash
# 1. env (cluster, Linux)
python -m venv ~/venvs/ears && source ~/venvs/ears/bin/activate
pip install -r requirements.txt

# 2. smoke test (small model, 4 docs) — run from repo root
python scripts/train_consolidate.py --model Qwen/Qwen2.5-1.5B-Instruct --num-docs 4

# 3. real run (7B on A100, bf16) — see slurm/train.slurm
sbatch slurm/train.slurm
```

Outputs: `outputs/<ts>/consolidation_results.csv` (per-step CR / RR / prior_acc) and the final
LoRA adapter in `outputs/<ts>/adapter/`.

> Note: Qwen2/Llama3 have no pad token; we set `pad_token = eos_token`. A100 → `bf16`; V100 → `fp16`
> (no native bf16 on Volta).

## Repo layout

```
ears/
├── configs/base.yaml
├── ears/
│   ├── config.py
│   ├── data/document_stream.py   # synthetic doc stream + general probe (MVP data)
│   ├── consolidation/rehearsal.py# prospective queries + teacher answers
│   ├── consolidation/distill.py  # context-to-memory distillation (LoRA on FFN)
│   ├── eval/metrics.py           # CR / RR
│   ├── segmentation/             # Phase 1 stub
│   ├── memory/                   # Phase 2 stub
│   └── controller/               # Phase 3 stub
├── scripts/train_consolidate.py  # MVP entry point
└── slurm/train.slurm
```

## MVP simplifications (to relax later)

- Teacher is always the **frozen base model** `M0`; the true Cortex sequential setting uses `M_{t-1}` as
  teacher + query replay (see `distill.py` TODOs).
- `lora` (Synaptic) only; swap in `zjunlp/cortex` for `structural` FFN expansion.
- Synthetic fact-sheet corpus instead of a real long-document benchmark.
