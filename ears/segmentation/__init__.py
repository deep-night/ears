"""Event segmentation (Phase 1) — PLACEHOLDER.

Will implement surprise-based boundary detection (EM-LLM style):
    surprise_t = -log p(next_token | prefix)
then smooth + threshold to split a document/experience stream into events,
and expose a scalar boundary strength b_i per event for the scheduler.

Kept empty on purpose: the MVP only needs unconditional consolidation.
"""

__all__: list = []
