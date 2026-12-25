"""Memory-lean causal-LM loss: apply the LM head only at supervised positions.
(Qwen2.5 has a 152k vocabulary; full-sequence fp32 logits OOM a 15 GB CPU box.)"""
import torch.nn.functional as F


def _base(model):
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return m


def target_loss(model, ids, att, lab):
    m = _base(model)
    body = getattr(m, m.base_model_prefix)  # .model (Qwen, Llama), .transformer (GPT-Neo)
    h = body(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    keep = tgt != -100
    logits = m.lm_head(h[keep])
    return F.cross_entropy(logits.float(), tgt[keep])
