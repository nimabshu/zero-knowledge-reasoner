# KFR track (Claude, CPU container)

Research log: can a language model reason strongly over its context, abstain when the
context is insufficient, and store as little world knowledge in its weights as possible?

Status: work in progress. See `docs/kfr_literature.md` for the literature review and
`docs/KFR_REPORT.md` (written at the end) for results.

## Layout
- `kfr/bench.py` - KFR-Diag, a paired diagnostic (factual / counterfactual / novel-entity /
  missing-premise variants of the same scenario) separating in-context reasoning from memory.
- `kfr/evaluate.py` - generative evaluation + latent-knowledge probe.
- `kfr/traingen.py` - knowledge-free training data (fictional entities only, quote-then-answer traces).
- `kfr/strip.py` - knowledge-stripping weight interventions.
- `kfr/external.py` - held-out external tests (ProofWriter-OWA, SQuAD v2, PopQA).
- `scripts/` - experiment entry points. `results/` - raw outputs.

## Compute
Experiments run on a 4-core CPU container (no GPU). `.mcp.json` registers the Google
Colab MCP server (`googlecolab/colab-mcp`); it only works when Claude Code runs on the
same machine as a browser with Colab open (it bridges via a localhost websocket), so it
could not be used from the cloud container this work ran in.
