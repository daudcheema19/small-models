# How models are chosen

Written down on 2026-12-25 before any test-set score was looked at.

- **Training setting:** for each task, the Qwen3-0.6B setting with the lowest validation log loss. The other models use the same one.
- **Reported result:** that setting for each model size. Extra seeds show how much luck matters; they are not picked from.
- **Demo model:** the smallest model that, after shrinking, is within 3 points of validation accuracy of the best shrunk one. SmolLM2-135M and
  360M are the candidates; the 0.6B is too big for a phone.
- **Opus prompt:** best validation accuracy out of three prompts, ties to the cheaper one (`common/opus_run.py`).
