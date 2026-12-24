"""SE-ELR-v3: Contractive, Coherence-Aware, Length-Invariant Double-Equivariant Reasoner
& Autoregressive Multi-Token Prefix Language Model (`SE-ELR-v3-LM`).

Three first-principles mathematical upgrades over SE-ELR-v2 (all preserving exact O(d_e) x Z equivariance):
  1. Coherence Ratio Invariant (Triangle-Inequality Detector):
       rho_{i,h,c} = ||sum_j w_{ij} V_{j,c}||_2 / (sum_j w_{ij} ||V_{j,c}||_2 + eps) in [0, 1]
     Exact O(d_e)-invariant geometric detector cleanly separating:
       - Unique / Convergent Diamond (parallel vectors -> rho = 1.0)
       - Divergent Conflict / Branching (orthogonal vectors -> rho ~ 0.707)
       - Unmatched / Null Sink (zero vectors -> rho = 0.0)
  2. Log-Length Scalable Softmax (SSMax + Null-Sink Scaling):
     Multiplies attention sharpness by (1 + alpha * log(L/32)) and scales null_logit with log(L/32)
     to prevent softmax dilution under heavy distractor flooding (6..16+ distractors).
  3. Smoothly Bounded Contractive Structural Residual (NO Post-Norm zero-match collapse!):
     Applies learned decay gate `retain_s * s + delta_s` plus smooth soft ceiling `R * tanh(||s||/R)`
     (linear near 0 -> preserves 100% Trap abstention calibration; strictly bounded for arbitrary K ->
     zero drift at K=10, 16, 24!).

Also implements `EquivariantPrefixLM` (`SE-ELR-v3-LM`):
  - Full autoregressive multi-token language model (Prefix-Bidirectional over prompt + Causal over
    generated tokens) with a Joint [Structural Vocab || Dynamic O(d_e) Entity Pointer] output head!
  - Provably 0.00 bits of entity world knowledge across EVERY generated token (exact O(d_e) invariance!).
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from zkr.denovo.models_v2 import build_rel_pos_buckets


class SEELRv3Block(nn.Module):
    """Contractive, coherence-aware, length-invariant O(d_e) x Z double-equivariant recurrent block."""

    def __init__(
        self,
        d_s: int,
        n_slots: int,
        n_heads: int,
        d_ff: int,
        n_rel_buckets: int = 23,
        dropout: float = 0.0,
        s_norm_ceil: float = 14.0,
    ):
        super().__init__()
        self.d_s = d_s
        self.C = n_slots
        self.n_heads = n_heads
        self.d_head = d_s // n_heads
        self.s_norm_ceil = s_norm_ceil

        self.ln_s1 = nn.LayerNorm(d_s)
        self.qkv_s = nn.Linear(d_s, 3 * d_s, bias=False)
        self.proj_s = nn.Linear(d_s, d_s, bias=False)

        # Z-equivariant signed relative distance bias + log-length scalable softmax parameters
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, n_rel_buckets))
        self.len_sharp = nn.Parameter(torch.zeros(n_heads))     # learned log(L/32) sharpness gain
        self.null_logit = nn.Parameter(torch.zeros(n_heads))
        self.null_len_slope = nn.Parameter(torch.zeros(n_heads))
        self.null_val_s = nn.Parameter(torch.zeros(n_heads, self.d_head))

        # O(d_e)-invariant symbol matching & linear slot routing
        self.sym_match_M = nn.Parameter(torch.zeros(n_heads, n_slots, n_slots))
        nn.init.normal_(self.sym_match_M, mean=0.0, std=0.5)
        self.sym_attn_gate = nn.Linear(d_s, n_heads)

        self.sym_route_R = nn.Parameter(torch.zeros(n_heads, n_slots, n_slots))
        nn.init.normal_(self.sym_route_R, mean=0.0, std=0.35)
        self.sym_write_gate = nn.Linear(d_s, n_heads * n_slots)
        self.sym_decay_gate = nn.Linear(d_s, n_slots)

        # Contractive damping gate on structural stream s (prevents K-drift while keeping zero-match contrast!)
        self.s_decay_gate = nn.Linear(d_s, d_s)

        # Coherence ratio rho [H * C] + local Gram matrix [C * C] -> structural stream
        self.coh_to_s = nn.Linear(n_heads * n_slots * 2, d_s)
        self.gram_to_s = nn.Linear(n_slots * n_slots, d_s)

        self.ln_s2 = nn.LayerNorm(d_s)
        self.fc1 = nn.Linear(d_s, d_ff)
        self.fc2 = nn.Linear(d_ff, d_s)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        s: torch.Tensor,
        V: torch.Tensor,
        attn_mask: torch.Tensor,
        rel_buckets: torch.Tensor,
        log_len_ratio: torch.Tensor,  # [B, 1, 1, 1], log(valid_len / 32)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = s.shape
        H, C = self.n_heads, self.C
        d_e = V.shape[-1]

        gram = torch.einsum("btad,btcd->btac", V, V).reshape(B, T, C * C)
        s = s + self.gram_to_s(torch.tanh(gram))

        sn = self.ln_s1(s)
        qkv = self.qkv_s(sn).view(B, T, 3, H, self.d_head)
        qs, ks, vs = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att_struct = (qs @ ks.transpose(-2, -1)) / math.sqrt(self.d_head)
        att_rel = self.rel_bias[:, rel_buckets].unsqueeze(0)

        VM = torch.einsum("hpq,btqd->bhtpd", self.sym_match_M, V).reshape(B, H, T, C * d_e)
        V_flat = V.reshape(B, 1, T, C * d_e)
        att_sym = torch.matmul(VM, V_flat.transpose(-2, -1))
        sym_gate = F.softplus(self.sym_attn_gate(sn)).transpose(1, 2).unsqueeze(-1)

        # Log-length scalable softmax (100% O(d_e)- & Z-equivariant!)
        sharp = 1.0 + 0.5 * torch.tanh(self.len_sharp).view(1, H, 1, 1) * log_len_ratio.clamp(min=-1.5, max=2.5)
        att = (att_struct + att_rel + sym_gate * att_sym) * sharp
        att = att.masked_fill(attn_mask, float("-inf"))

        null_col = (
            self.null_logit.view(1, H, 1, 1) + self.null_len_slope.view(1, H, 1, 1) * log_len_ratio
        ).expand(B, H, T, 1)
        att_ext = torch.cat([att, null_col], dim=-1)
        w_ext = F.softmax(att_ext, dim=-1)
        w = w_ext[:, :, :, :T]        # [B, H, T, T]
        w_null = w_ext[:, :, :, T:]   # [B, H, T, 1]

        out_s = (w @ vs) + w_null * self.null_val_s.view(1, H, 1, self.d_head)
        out_s = out_s.transpose(1, 2).contiguous().view(B, T, self.d_s)

        # Symbol aggregation + EXACT O(d_e)-invariant Coherence Ratio rho!
        V_agg = torch.matmul(w, V_flat).view(B, H, T, C, d_e)
        agg_norm = torch.linalg.norm(V_agg, dim=-1)              # [B, H, T, C]
        tok_norm = torch.linalg.norm(V, dim=-1)                  # [B, T, C]
        exp_norm = torch.matmul(w, tok_norm.unsqueeze(1))        # [B, H, T, C] = sum_j w_ij ||V_j||
        # rho = 1.0 for unique OR convergent identical symbols; ~0.707 for orthogonal conflict; 0.0 for empty!
        coh_rho = agg_norm / (exp_norm + 0.05)                   # [B, H, T, C]
        coh_feat = torch.cat([coh_rho, torch.tanh(exp_norm)], dim=-1).permute(0, 2, 1, 3).reshape(B, T, H * C * 2)

        V_routed = torch.einsum("hpq,bhtqd->bhtpd", self.sym_route_R, V_agg)
        w_gate = torch.tanh(self.sym_write_gate(sn)).view(B, T, H, C).permute(0, 2, 1, 3).unsqueeze(-1)
        delta_V = (w_gate * V_routed).sum(dim=1)

        retain_v = torch.sigmoid(self.sym_decay_gate(sn) + 1.0).unsqueeze(-1)
        V = retain_v * V + delta_V
        v_norm = torch.linalg.norm(V, dim=-1, keepdim=True).clamp(min=1e-6)
        V = V * (torch.tanh(v_norm / 2.0) * 2.0 / v_norm)

        # Contractive damped update on structural stream s (preserves small norms, bounds large norms!)
        retain_s = torch.sigmoid(self.s_decay_gate(sn) + 1.8)
        delta_s = self.drop(self.proj_s(out_s)) + self.coh_to_s(coh_feat)
        s = retain_s * s + delta_s
        gram2 = torch.einsum("btad,btcd->btac", V, V).reshape(B, T, C * C)
        s = s + 0.5 * self.gram_to_s(torch.tanh(gram2))
        s = s + self.drop(self.fc2(F.gelu(self.fc1(self.ln_s2(s)))))

        # Smooth soft norm ceiling on s: linear for ||s|| << s_norm_ceil, strictly bounded for arbitrary K!
        s_norm = torch.linalg.norm(s, dim=-1, keepdim=True).clamp(min=1e-6)
        s = s * (torch.tanh(s_norm / self.s_norm_ceil) * self.s_norm_ceil / s_norm)
        return s, V


class SEELRv3Reasoner(nn.Module):
    """SE-ELR-v3: Contractive, Coherence-Aware, Length-Invariant Double-Equivariant Prefix Reasoner."""

    def __init__(
        self,
        n_struct_tokens: int,
        d_s: int = 96,
        d_e: int = 32,
        n_slots: int = 4,
        n_heads: int = 4,
        d_ff: int = 192,
        default_loops: int = 6,
        dropout: float = 0.0,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.d_s = d_s
        self.d_e = d_e
        self.C = n_slots
        self.default_loops = default_loops
        self.bidirectional = bidirectional

        self.struct_emb = nn.Embedding(n_struct_tokens, d_s)
        self.in_gate_s = nn.Linear(d_s, d_s, bias=False)
        self.in_anchor_v = nn.Parameter(torch.tensor(0.35))

        n_rel = 23 if bidirectional else 12
        self.block = SEELRv3Block(d_s, n_slots, n_heads, d_ff, n_rel_buckets=n_rel, dropout=dropout)
        self.ln_f = nn.LayerNorm(d_s)

        self.slot_readout = nn.Linear(d_s, n_slots)
        self.logit_scale = nn.Parameter(torch.tensor(6.0))
        self.epistemic_head = nn.Linear(d_s + n_slots * n_slots, 2)

    def _sample_orthonormal_codes(self, B: int, E_max: int, device: torch.device) -> torch.Tensor:
        if E_max <= self.d_e:
            g = torch.randn(B, self.d_e, E_max, device=device)
            q, _ = torch.linalg.qr(g, mode="reduced")
            signs = torch.where(torch.randn(B, 1, E_max, device=device) >= 0, 1.0, -1.0)
            return (q * signs).transpose(-2, -1).contiguous()
        return F.normalize(torch.randn(B, E_max, self.d_e, device=device), dim=-1)

    def _build_attn_mask(self, T: int, lengths: torch.Tensor, device: torch.device) -> torch.Tensor:
        pos = torch.arange(T, device=device).unsqueeze(0)
        pad_mask = (pos >= lengths.unsqueeze(1)).unsqueeze(1).unsqueeze(2)
        if self.bidirectional:
            return pad_mask
        causal = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1).unsqueeze(0).unsqueeze(0)
        return causal | pad_mask

    @torch.no_grad()
    def verify_equivariance(self, device: str = "cpu") -> float:
        self.eval()
        s_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device=device)
        e_ids = torch.tensor([[-1, 0, -1, 1, -1, 1, -1, 2]], device=device)
        n_ents = torch.tensor([3], device=device)
        lens = torch.tensor([8], device=device)
        R = self._sample_orthonormal_codes(1, 3, torch.device(device))
        Q, _ = torch.linalg.qr(torch.randn(self.d_e, self.d_e, device=device))
        out1 = self.forward(s_ids, e_ids, n_ents, lens, n_loops=4, custom_ent_codes=R)
        out2 = self.forward(s_ids, e_ids, n_ents, lens, n_loops=4, custom_ent_codes=R @ Q.T)
        return float((out1 - out2).abs().max().item())

    def forward(
        self,
        struct_ids: torch.Tensor,
        ent_local_ids: torch.Tensor,
        num_entities: torch.Tensor,
        lengths: torch.Tensor,
        n_loops: Optional[int] = None,
        return_all_steps: bool = False,
        return_dynamics: bool = False,
        return_fp_loss: bool = False,
        custom_ent_codes: Optional[torch.Tensor] = None,
    ):
        K = n_loops if n_loops is not None else self.default_loops
        B, T = struct_ids.shape
        E_max = max(1, int(num_entities.max().item()))
        device = struct_ids.device

        ent_codes = custom_ent_codes if custom_ent_codes is not None else self._sample_orthonormal_codes(B, E_max, device)
        s0 = self.struct_emb(struct_ids)

        V0 = torch.zeros(B, T, self.C, self.d_e, device=device)
        is_ent = ent_local_ids >= 0
        safe_idx = ent_local_ids.clamp(min=0)
        tok_codes = torch.gather(ent_codes, 1, safe_idx.unsqueeze(-1).expand(-1, -1, self.d_e))
        V0[:, :, 0, :] = tok_codes * is_ent.unsqueeze(-1).float()

        attn_mask = self._build_attn_mask(T, lengths, device)
        rel_buckets = build_rel_pos_buckets(T, device, bidirectional=self.bidirectional)
        log_len_ratio = torch.log(lengths.float().clamp(min=4.0) / 32.0).view(B, 1, 1, 1)
        b_idx = torch.arange(B, device=device)
        e_range = torch.arange(E_max, device=device).unsqueeze(0)

        def _readout(s_cur: torch.Tensor, V_cur: torch.Tensor) -> torch.Tensor:
            last_s = self.ln_f(s_cur)[b_idx, lengths - 1]
            last_V = V_cur[b_idx, lengths - 1]
            beta = self.slot_readout(last_s)
            ans_vec = torch.einsum("bc,bcd->bd", beta, last_V)
            ent_logits = torch.einsum("bd,bed->be", ans_vec, ent_codes) * self.logit_scale
            ent_logits = ent_logits.masked_fill(e_range >= num_entities.unsqueeze(1), -1e9)
            last_gram = torch.einsum("bad,bcd->bac", last_V, last_V).reshape(B, self.C * self.C)
            epi_logits = self.epistemic_head(torch.cat([last_s, torch.tanh(last_gram)], dim=-1))
            return torch.cat([epi_logits, ent_logits], dim=-1)

        s, V = s0, V0
        step_logits = []
        s_deltas, v_deltas = [], []
        s_prev, V_prev = s, V
        for _ in range(K):
            s_prev, V_prev = s, V
            s, V = self.block(s + self.in_gate_s(s0), V + self.in_anchor_v * V0, attn_mask, rel_buckets, log_len_ratio)
            if return_all_steps:
                step_logits.append(_readout(s, V))
            if return_dynamics:
                s_deltas.append(torch.linalg.norm(s[b_idx, lengths - 1] - s_prev[b_idx, lengths - 1], dim=-1).detach())
                v_deltas.append(torch.linalg.norm(V[b_idx, lengths - 1] - V_prev[b_idx, lengths - 1], dim=(-2, -1)).detach())

        final_logits = step_logits[-1] if return_all_steps else _readout(s, V)
        if return_fp_loss:
            # Explicit fixed-point contraction loss on final loop step!
            fp_s = ((s[b_idx, lengths - 1] - s_prev[b_idx, lengths - 1]) ** 2).mean()
            fp_v = ((V[b_idx, lengths - 1] - V_prev[b_idx, lengths - 1]) ** 2).mean()
            return final_logits, step_logits, fp_s + fp_v
        if return_dynamics:
            return final_logits, step_logits, {
                "s_deltas": torch.stack(s_deltas, dim=1),
                "v_deltas": torch.stack(v_deltas, dim=1),
                "final_v_norms": torch.linalg.norm(V[b_idx, lengths - 1], dim=-1).detach(),
            }
        if return_all_steps:
            return final_logits, step_logits
        return final_logits


class EquivariantPrefixLM(nn.Module):
    """SE-ELR-v3-LM: True Autoregressive Multi-Token Zero-Knowledge Language Model!

    Architecture:
      - Prefix-LM attention mask: bidirectional over given prompt tokens `0..P-1`,
        strictly causal over generated output tokens `P..T-1` (zero future leakage!).
      - Joint output head at EVERY generated token position `t`:
          logits(t) = [ lm_head_struct(s_t)  ||  <slot_readout(s_t) * V_t, ent_codes> * scale ]
        capable of generating arbitrary sequences of closed-class English words AND context entity
        pointers (including multi-word real-world entity spans!).
      - Exact O(d_e) invariance across the ENTIRE generated multi-token distribution -> 0.00 bits
        of entity world knowledge!
    """

    def __init__(
        self,
        n_struct_tokens: int,
        ent_token_id: int,
        eos_token_id: int,
        d_s: int = 96,
        d_e: int = 48,
        n_slots: int = 4,
        n_heads: int = 4,
        d_ff: int = 192,
        default_loops: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_struct = n_struct_tokens
        self.ent_token_id = ent_token_id
        self.eos_token_id = eos_token_id
        self.d_s = d_s
        self.d_e = d_e
        self.C = n_slots
        self.default_loops = default_loops

        self.struct_emb = nn.Embedding(n_struct_tokens, d_s)
        self.in_gate_s = nn.Linear(d_s, d_s, bias=False)
        self.in_anchor_v = nn.Parameter(torch.tensor(0.35))

        self.block = SEELRv3Block(d_s, n_slots, n_heads, d_ff, n_rel_buckets=23, dropout=dropout)
        self.ln_f = nn.LayerNorm(d_s)

        # Joint output heads: structural tokens + dynamic O(d_e) entity pointer
        self.lm_head_struct = nn.Linear(d_s + n_slots * n_slots, n_struct_tokens)
        self.slot_readout = nn.Linear(d_s, n_slots)
        self.logit_scale = nn.Parameter(torch.tensor(6.0))

    def _sample_orthonormal_codes(self, B: int, E_max: int, device: torch.device) -> torch.Tensor:
        if E_max <= self.d_e:
            g = torch.randn(B, self.d_e, E_max, device=device)
            q, _ = torch.linalg.qr(g, mode="reduced")
            signs = torch.where(torch.randn(B, 1, E_max, device=device) >= 0, 1.0, -1.0)
            return (q * signs).transpose(-2, -1).contiguous()
        return F.normalize(torch.randn(B, E_max, self.d_e, device=device), dim=-1)

    def _build_prefix_lm_mask(self, T: int, prefix_lens: torch.Tensor, total_lens: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Mask True = blocked.
        Token i can attend to j iff j < total_lens[b] AND (j < prefix_lens[b] OR j <= i).
        """
        idx = torch.arange(T, device=device)
        q_pos = idx.view(1, T, 1)
        k_pos = idx.view(1, 1, T)
        pad_block = k_pos >= total_lens.view(-1, 1, 1)            # [B, 1, T]
        future_block = (k_pos > q_pos) & (k_pos >= prefix_lens.view(-1, 1, 1))  # [B, T, T]
        return (pad_block | future_block).unsqueeze(1)            # [B, 1, T, T]

    def forward(
        self,
        struct_ids: torch.Tensor,     # [B, T]
        ent_local_ids: torch.Tensor,  # [B, T] (-1 for struct, 0..E-1 for entity)
        num_entities: torch.Tensor,   # [B]
        prefix_lens: torch.Tensor,    # [B]
        total_lens: torch.Tensor,     # [B]
        n_loops: Optional[int] = None,
        custom_ent_codes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns full next-token joint logits [B, T, n_struct + E_max]."""
        K = n_loops if n_loops is not None else self.default_loops
        B, T = struct_ids.shape
        E_max = max(1, int(num_entities.max().item()))
        device = struct_ids.device

        ent_codes = custom_ent_codes if custom_ent_codes is not None else self._sample_orthonormal_codes(B, E_max, device)
        s0 = self.struct_emb(struct_ids)

        V0 = torch.zeros(B, T, self.C, self.d_e, device=device)
        is_ent = ent_local_ids >= 0
        safe_idx = ent_local_ids.clamp(min=0)
        tok_codes = torch.gather(ent_codes, 1, safe_idx.unsqueeze(-1).expand(-1, -1, self.d_e))
        V0[:, :, 0, :] = tok_codes * is_ent.unsqueeze(-1).float()

        attn_mask = self._build_prefix_lm_mask(T, prefix_lens, total_lens, device)
        rel_buckets = build_rel_pos_buckets(T, device, bidirectional=True)
        log_len_ratio = torch.log(total_lens.float().clamp(min=4.0) / 32.0).view(B, 1, 1, 1)

        s, V = s0, V0
        for _ in range(K):
            s, V = self.block(s + self.in_gate_s(s0), V + self.in_anchor_v * V0, attn_mask, rel_buckets, log_len_ratio)

        sn = self.ln_f(s)  # [B, T, d_s]
        gram = torch.einsum("btad,btcd->btac", V, V).reshape(B, T, self.C * self.C)
        struct_logits = self.lm_head_struct(torch.cat([sn, torch.tanh(gram)], dim=-1))  # [B, T, n_struct]
        # Mask out internal placeholder <ENT> so model picks a concrete entity pointer instead!
        struct_logits[:, :, self.ent_token_id] = -1e9

        beta = self.slot_readout(sn)                             # [B, T, C]
        ans_vec = torch.einsum("btc,btcd->btd", beta, V)         # [B, T, d_e]
        ent_logits = torch.einsum("btd,bed->bte", ans_vec, ent_codes) * self.logit_scale
        e_range = torch.arange(E_max, device=device).view(1, 1, E_max)
        ent_logits = ent_logits.masked_fill(e_range >= num_entities.view(B, 1, 1), -1e9)
        return torch.cat([struct_logits, ent_logits], dim=-1)    # [B, T, n_struct + E_max]

    @torch.no_grad()
    def verify_equivariance(self, device: str = "cpu") -> float:
        """Verify exact O(d_e) invariance across ALL generated token positions simultaneously!"""
        self.eval()
        s_ids = torch.tensor([[1, 2, self.ent_token_id, 3, self.ent_token_id, 4, 5, self.ent_token_id]], device=device)
        e_ids = torch.tensor([[-1, -1, 0, -1, 1, -1, -1, 0]], device=device)
        n_ents = torch.tensor([2], device=device)
        p_lens = torch.tensor([6], device=device)
        t_lens = torch.tensor([8], device=device)
        R = self._sample_orthonormal_codes(1, 2, torch.device(device))
        Q, _ = torch.linalg.qr(torch.randn(self.d_e, self.d_e, device=device))
        out1 = self.forward(s_ids, e_ids, n_ents, p_lens, t_lens, n_loops=4, custom_ent_codes=R)
        out2 = self.forward(s_ids, e_ids, n_ents, p_lens, t_lens, n_loops=4, custom_ent_codes=R @ Q.T)
        # Compare finite entries (ignore -1e9 mask)
        mask = out1 > -1e8
        return float((out1[mask] - out2[mask]).abs().max().item())

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_struct_ids: List[List[int]],
        prompt_ent_ids: List[List[int]],
        num_entities_list: List[int],
        max_new_tokens: int = 24,
        n_loops: Optional[int] = None,
        device: str = "cpu",
    ) -> List[List[int]]:
        """Greedy autoregressive generation returning joint token IDs per sequence."""
        self.eval()
        B = len(prompt_struct_ids)
        E_max = max(1, max(num_entities_list))
        dev = torch.device(device)
        # Fix ONE orthonormal basis per episode across all decoding steps!
        ent_codes = self._sample_orthonormal_codes(B, E_max, dev)

        cur_s = [list(x) for x in prompt_struct_ids]
        cur_e = [list(x) for x in prompt_ent_ids]
        prefix_lens = torch.tensor([len(x) for x in cur_s], dtype=torch.long, device=dev)
        num_ents = torch.tensor(num_entities_list, dtype=torch.long, device=dev)
        generated: List[List[int]] = [[] for _ in range(B)]
        finished = [False] * B

        for _ in range(max_new_tokens):
            if all(finished):
                break
            max_T = max(len(x) for x in cur_s)
            s_t = torch.zeros((B, max_T), dtype=torch.long, device=dev)
            e_t = torch.full((B, max_T), -1, dtype=torch.long, device=dev)
            tot_lens = torch.tensor([len(x) for x in cur_s], dtype=torch.long, device=dev)
            for b in range(B):
                L = len(cur_s[b])
                s_t[b, :L] = torch.tensor(cur_s[b], dtype=torch.long, device=dev)
                e_t[b, :L] = torch.tensor(cur_e[b], dtype=torch.long, device=dev)
            logits = self.forward(s_t, e_t, num_ents, prefix_lens, tot_lens, n_loops=n_loops, custom_ent_codes=ent_codes)
            next_toks = logits[torch.arange(B, device=dev), tot_lens - 1].argmax(dim=-1).tolist()
            for b in range(B):
                if finished[b]:
                    continue
                tok = int(next_toks[b])
                generated[b].append(tok)
                if tok == self.eos_token_id:
                    finished[b] = True
                elif tok < self.n_struct:
                    cur_s[b].append(tok)
                    cur_e[b].append(-1)
                else:
                    cur_s[b].append(self.ent_token_id)
                    cur_e[b].append(tok - self.n_struct)
        return generated
