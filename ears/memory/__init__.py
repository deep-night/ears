"""Event-structured memory (Phase 2) — PLACEHOLDER.

Will store, per event: raw context, a gist (LLM summary), and per-event replay
counts. This is what the scheduler's "gist" / "skip" actions write into, and what
"consolidate" / "generate+replay" read from.

Kept empty on purpose: the MVP only needs unconditional consolidation.
"""

__all__: list = []
