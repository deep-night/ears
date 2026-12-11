"""EARS: Event-Aware Replay Scheduling.

Continual memory consolidation for LLMs: a meta-controller schedules, over an
event-structured memory, *which* experiences get consolidated into parameters
(Cortex-style), *which* get abstracted to gist, *which* get replayed, and *which*
get skipped — to maximise long-document / knowledge-stream QA while not forgetting.

MVP scope (this commit): document stream -> unconditional FFN distillation -> CR/RR.
"""

__version__ = "0.1.0"
