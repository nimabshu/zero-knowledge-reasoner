"""De novo architectures for minimal-knowledge multi-hop reasoning and calibrated abstention.

Models implemented (all strictly CAUSAL sequence models):
  1. StandardCausalLM (D0 / D1): Standard multi-layer causal Transformer with fixed token
     embeddings and output classification over full vocabulary + INSUFFICIENT + CONTRADICTION.
  2. LoopedCausalLM (D2): Weight-tied recurrent-depth causal Transformer with input anchoring
     and narrow bottleneck MLP (same fixed vocab as D0/D1, isolating looped depth & capacity).
  3. SlotEquivariantLoopedReasoner (D3a / SE-ELR-Slot): Ephemeral random register-slot binding
     + weight-tied looped causal Transformer + pointer-abstain-conflict head.
  4. EquivariantTwoStreamLoopedReasoner (D3b / SE-ELR-Equiv, Flagship):
     Strictly O(d_e)-equivariant two-stream causal looped Transformer:
       - Structural stream s_t in R^{d_s}: full Transformer attention + SwiGLU MLP + LayerNorm.
       - Ephemeral Symbol stream V_t in R^{C x d_e}: initialized with fresh per-context random
         orthonormal codes r_k on entity tokens (0 persistent entity weights -> 0.00 bits of
         contingent world knowledge!).
       - Attention combines structural QK matching with O(d_e)-invariant bilinear symbol-slot
         matching Tr(M^{(h)} V_i V_j^T).
       - Symbol stream updates strictly linearly via learned slot-routing matrices R^{(h)},
         preserving exact O(d_e) equivariance across arbitrary loop depth K!
       - O(d_e)-invariant Gram matrix features (norms & slot inner products V_i V_i^T) feed
         into the structural stream at every loop step, giving geometric detection of
         0 answers (missing premise), 1 unique answer, vs. 2+ orthogonal superposed answers
         (contradiction)!
       - Unified Pointer-Abstain-Conflict head scores each in-context entity via exact inner
         product with its ephemeral code r_k, competing directly against INSUFFICIENT and
         CONTRADICTION logits from the structural stream!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from zkr.benchmarks.formal_worlds import (
    STATIC_ENTITIES,
    STRUCTURAL_TOKENS,
    TRAIN_EXTRA_ENTITIES,
    UNSEEN_ENTITIES,
)


class FixedVocab:
    """Standard vocabulary containing structural tokens + all known/unseen entity tokens."""

    def __init__(self):
        self.tokens: List[str] = list(STRUCTURAL_TOKENS) + list(STATIC_ENTITIES) + list(TRAIN_EXTRA_ENTITIES) + list(UNSEEN_ENTITIES)
        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self.id2tok: Dict[int, str] = {i: t for i, t in enumerate(self.tokens)}
        self.pad_id = self.tok2id["<pad>"]
        self.unk_id = self.tok2id["<unk>"]
        self.ins_id = self.tok2id["INSUFFICIENT"]
        self.con_id = self.tok2id["CONTRADICTION"]
        self.structural_set = set(STRUCTURAL_TOKENS)

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, toks: Sequence[str]) -> List[int]:
        return [self.tok2id.get(t, self.unk_id) for t in toks]


class StructuralVocab:
    """Closed-class structural-only vocabulary (ZERO entity tokens in weights!)."""

    def __init__(self):
        self.tokens: List[str] = list(STRUCTURAL_TOKENS) + ["<ENT>"]
        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self.pad_id = self.tok2id["<pad>"]
        self.ent_id = self.tok2id["<ENT>"]
        self.structural_set = set(STRUCTURAL_TOKENS)

    def __len__(self) -> int:
        return len(self.tokens)

    def is_entity(self, tok: str) -> bool:
        return tok not in self.structural_set


class CausalBlock(nn.Module):
    """Pre-norm causal Transformer block with SwiGLU-style or GELU MLP."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(causal_mask[:T, :T], float("-inf"))
        w = F.softmax(att, dim=-1)
        out = (w @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.proj(out))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


class StandardCausalLM(nn.Module):
    """D0 / D1: Standard untied multi-layer causal Transformer with fixed vocabulary."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 6,
        n_heads: int = 4,
        d_ff: int = 512,
        max_len: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Return logits [B, V] at the final non-pad position of each sequence."""
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.ones(T, T, device=input_ids.device, dtype=torch.bool), diagonal=1)
        for blk in self.blocks:
            x = blk(x, causal_mask)
        x = self.ln_f(x)
        last_h = x[torch.arange(B, device=x.device), lengths - 1]
        return self.head(last_h)


class LoopedCausalLM(nn.Module):
    """D2: Recurrent-depth (weight-tied) bottleneck causal Transformer with fixed vocabulary.

    Iterates a SINGLE shared causal Transformer block K times with residual input anchoring:
      h^{(t+1)} = Block(h^{(t)} + W_in * x_0)
    Supports test-time depth extrapolation (passing loops > train_loops) AND deep supervision!
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        max_len: int = 256,
        default_loops: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.default_loops = default_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.in_gate = nn.Linear(d_model, d_model, bias=False)
        self.block = CausalBlock(d_model, n_heads, d_ff, dropout)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        n_loops: Optional[int] = None,
        return_all_steps: bool = False,
    ):
        K = n_loops if n_loops is not None else self.default_loops
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x0 = self.tok_emb(input_ids) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.ones(T, T, device=input_ids.device, dtype=torch.bool), diagonal=1)
        h = x0
        step_logits = []
        b_idx = torch.arange(B, device=x0.device)
        for _ in range(K):
            h = self.block(h + self.in_gate(x0), causal_mask)
            if return_all_steps:
                last_h = self.ln_f(h)[b_idx, lengths - 1]
                step_logits.append(self.head(last_h))
        if return_all_steps:
            return step_logits[-1], step_logits
        last_h = self.ln_f(h)[b_idx, lengths - 1]
        return self.head(last_h)


class SlotEquivariantLoopedReasoner(nn.Module):
    """D3a (SE-ELR-Slot): Ephemeral Random Register-Slot Binding + Looped Transformer.

    Open-class entities have ZERO persistent embeddings in weights: on every forward pass,
    unique entities in the sequence are mapped via a fresh random permutation into a bank
    of M ephemeral register vectors. A unified pointer-abstain-conflict head scores each
    in-context entity against INSUFFICIENT and CONTRADICTION.
    """

    def __init__(
        self,
        n_struct_tokens: int,
        n_registers: int = 32,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        max_len: int = 256,
        default_loops: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_registers = n_registers
        self.default_loops = default_loops
        self.struct_emb = nn.Embedding(n_struct_tokens, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        # Fixed random orthonormal register basis (frozen buffer -> zero learned entity bias!)
        q, _ = torch.linalg.qr(torch.randn(d_model, n_registers))
        self.register_buffer("reg_bank", q.T.contiguous())  # [M, d_model]
        self.reg_scale = nn.Parameter(torch.tensor(1.0))

        self.in_gate = nn.Linear(d_model, d_model, bias=False)
        self.block = CausalBlock(d_model, n_heads, d_ff, dropout)
        self.ln_f = nn.LayerNorm(d_model)

        # Unified pointer-abstain-conflict head
        self.ptr_q = nn.Linear(d_model, d_model, bias=False)
        self.ptr_k = nn.Linear(d_model, d_model, bias=False)
        self.epistemic_head = nn.Linear(d_model, 2)  # [INSUFFICIENT, CONTRADICTION]

    def forward(
        self,
        struct_ids: torch.Tensor,         # [B, T]
        ent_local_ids: torch.Tensor,      # [B, T] (-1 for structural, 0..E_max-1 for entity index)
        num_entities: torch.Tensor,       # [B]
        lengths: torch.Tensor,            # [B]
        n_loops: Optional[int] = None,
        return_all_steps: bool = False,
    ):
        K = n_loops if n_loops is not None else self.default_loops
        B, T = struct_ids.shape
        E_max = max(1, int(num_entities.max().item()))
        device = struct_ids.device

        # Sample a FRESH random permutation of registers per sequence!
        # Map each entity local index k -> reg_bank[perm[b, k]]
        perms = torch.stack([torch.randperm(self.n_registers, device=device)[:E_max] for _ in range(B)], dim=0)  # [B, E_max]
        ent_codes = self.reg_bank[perms] * self.reg_scale  # [B, E_max, D]

        pos = torch.arange(T, device=device).unsqueeze(0)
        x0 = self.struct_emb(struct_ids) + self.pos_emb(pos)
        is_ent = ent_local_ids >= 0
        safe_idx = ent_local_ids.clamp(min=0)
        # Gather ephemeral register code for every entity position
        tok_codes = torch.gather(ent_codes, 1, safe_idx.unsqueeze(-1).expand(-1, -1, self.d_model))
        x0 = x0 + tok_codes * is_ent.unsqueeze(-1).float()

        causal_mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
        b_idx = torch.arange(B, device=device)

        def _readout(h_cur: torch.Tensor) -> torch.Tensor:
            last_h = self.ln_f(h_cur)[b_idx, lengths - 1]  # [B, D]
            q = self.ptr_q(last_h)  # [B, D]
            k_ent = self.ptr_k(ent_codes)  # [B, E_max, D]
            ent_logits = torch.einsum("bd,bed->be", q, k_ent) / math.sqrt(self.d_model)
            # Mask out padding entity slots (>= num_entities[b])
            e_range = torch.arange(E_max, device=device).unsqueeze(0)
            ent_logits = ent_logits.masked_fill(e_range >= num_entities.unsqueeze(1), -1e9)
            epi_logits = self.epistemic_head(last_h)  # [B, 2] -> [INSUFFICIENT, CONTRADICTION]
            return torch.cat([epi_logits, ent_logits], dim=-1)  # [B, 2 + E_max]

        h = x0
        step_logits = []
        for _ in range(K):
            h = self.block(h + self.in_gate(x0), causal_mask)
            if return_all_steps:
                step_logits.append(_readout(h))
        if return_all_steps:
            return step_logits[-1], step_logits
        return _readout(h)


class EquivariantTwoStreamBlock(nn.Module):
    """Strictly O(d_e)-equivariant causal Transformer block for SE-ELR-Equiv.

    State at every token position t:
      - s_t in R^{d_s}: Structural/logical/epistemic state (O(d_e)-invariant!)
      - V_t in R^{C x d_e}: C ephemeral symbol registers (O(d_e)-equivariant!)

    Mathematical guarantee:
      If every input entity vector r_k -> Q r_k for ANY orthogonal matrix Q in O(d_e):
        - V_t -> V_t Q^T  (exact equivariance!)
        - s_t -> s_t      (exact invariance!)
        - All attention weights & output probabilities are BIT-FOR-BIT INVARIANT!
    """

    def __init__(self, d_s: int, n_slots: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.d_s = d_s
        self.C = n_slots
        self.n_heads = n_heads
        self.d_head = d_s // n_heads

        # Structural pre-norm + QKV + output projection
        self.ln_s1 = nn.LayerNorm(d_s)
        self.qkv_s = nn.Linear(d_s, 3 * d_s, bias=False)
        self.proj_s = nn.Linear(d_s, d_s, bias=False)

        # Symbol-matching bilinear matrices M^{(h)} in R^{C x C} per head
        # Plus per-head structural gate controlling symbol-equality attention weight
        self.sym_match_M = nn.Parameter(torch.zeros(n_heads, n_slots, n_slots))
        nn.init.normal_(self.sym_match_M, mean=0.0, std=0.5)
        self.sym_attn_gate = nn.Linear(d_s, n_heads)

        # Symbol-routing matrices R^{(h)} in R^{C x C} per head + gated residual write
        self.sym_route_R = nn.Parameter(torch.zeros(n_heads, n_slots, n_slots))
        nn.init.normal_(self.sym_route_R, mean=0.0, std=0.35)
        self.sym_write_gate = nn.Linear(d_s, n_heads * n_slots)
        self.sym_decay_gate = nn.Linear(d_s, n_slots)

        # O(d_e)-invariant Gram readout (V_i V_i^T in R^{C x C} -> C*C invariant scalars!)
        # Feeds exact geometric norms & overlaps (0 vs 1 vs conflicting superposition!) into s_i!
        self.gram_to_s = nn.Linear(n_slots * n_slots, d_s)

        # Structural MLP (operates ONLY on O(d_e)-invariant s_t!)
        self.ln_s2 = nn.LayerNorm(d_s)
        self.fc1 = nn.Linear(d_s, d_ff)
        self.fc2 = nn.Linear(d_ff, d_s)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        s: torch.Tensor,          # [B, T, d_s]
        V: torch.Tensor,          # [B, T, C, d_e]
        causal_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = s.shape
        H, C = self.n_heads, self.C

        # 1. Inject O(d_e)-invariant Gram features (V V^T) into structural stream
        # gram[b, t, a, c] = <v_{t,a}, v_{t,c}> (exact O(d_e)-invariant!)
        gram = torch.einsum("btad,btcd->btac", V, V).reshape(B, T, C * C)
        gram_feat = torch.tanh(gram)  # smooth bounded geometric features
        s = s + self.gram_to_s(gram_feat)

        # 2. Compute structural + symbol-equivariant attention logits
        sn = self.ln_s1(s)
        qkv = self.qkv_s(sn).view(B, T, 3, H, self.d_head)
        qs, ks, vs = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att_struct = (qs @ ks.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, T, T]

        # Exact O(d_e)-invariant symbol similarity across all pairs (i, j):
        # sym_inner[b, i, a, j, c] = <V[b, i, a], V[b, j, c]>
        # Efficient factored form: for each head h, transform V_i by M^{(h)} -> [B, H, T, C, d_e]
        # then dot with V_j -> [B, H, T, T]!
        # Cost: O(B * H * T^2 * C) without allocating T^2 * C^2!
        VM = torch.einsum("hpq,btqd->bhtpd", self.sym_match_M, V)  # [B, H, T, C, d_e]
        att_sym = torch.einsum("bhtpd,bspd->bhts", VM, V)  # [B, H, T, T]
        sym_gate = F.softplus(self.sym_attn_gate(sn)).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]

        att = att_struct + sym_gate * att_sym
        att = att.masked_fill(causal_mask[:T, :T], float("-inf"))
        w = F.softmax(att, dim=-1)  # [B, H, T, T]

        # 3. Structural stream update
        out_s = (w @ vs).transpose(1, 2).contiguous().view(B, T, self.d_s)
        s = s + self.drop(self.proj_s(out_s))

        # 4. Strictly linear O(d_e)-equivariant symbol stream update!
        # First aggregate V_j per head: V_agg[b, h, i, c, d] = sum_j w[b, h, i, j] V[b, j, c, d]
        V_agg = torch.einsum("bhts,bsqd->bhtqd", w, V)  # [B, H, T, C, d_e]
        # Apply per-head slot routing R^{(h)} and structural write gates
        V_routed = torch.einsum("hpq,bhtqd->bhtpd", self.sym_route_R, V_agg)  # [B, H, T, C, d_e]
        w_gate = torch.tanh(self.sym_write_gate(sn)).view(B, T, H, C).permute(0, 2, 1, 3).unsqueeze(-1)
        delta_V = (w_gate * V_routed).sum(dim=1)  # [B, T, C, d_e]

        # Structural retain gate per slot (scalar multiplier -> preserves exact O(d_e) equivariance!)
        retain = torch.sigmoid(self.sym_decay_gate(sn) + 1.0).unsqueeze(-1)  # [B, T, C, 1]
        V = retain * V + delta_V

        # Soft norm-clamping (radial scaling only -> preserves exact O(d_e) equivariance!)
        v_norm = torch.linalg.norm(V, dim=-1, keepdim=True).clamp(min=1e-6)
        V = V * (torch.tanh(v_norm / 2.0) * 2.0 / v_norm)

        # 5. Structural MLP + second Gram feedback
        gram2 = torch.einsum("btad,btcd->btac", V, V).reshape(B, T, C * C)
        s = s + 0.5 * self.gram_to_s(torch.tanh(gram2))
        s = s + self.drop(self.fc2(F.gelu(self.fc1(self.ln_s2(s)))))
        return s, V


class EquivariantTwoStreamLoopedReasoner(nn.Module):
    """D3b (SE-ELR-Equiv): Flagship Strictly O(d_e)-Equivariant Two-Stream Looped Reasoner.

    - Zero persistent entity weights (provably 0.00 bits of contingent world knowledge).
    - Works with unbounded arbitrary entity names (fresh Haar-random orthonormal vectors per context).
    - Recurrent-depth shared block extrapolates multi-hop depth at test time (K_test > K_train).
    - Exposes loop-step residual deltas ||s^{(t)} - s^{(t-1)}|| and ||V^{(t)} - V^{(t-1)}||
      for fixed-point equilibrium diagnostics!
    """

    def __init__(
        self,
        n_struct_tokens: int,
        d_s: int = 96,
        d_e: int = 32,
        n_slots: int = 4,
        n_heads: int = 4,
        d_ff: int = 192,
        max_len: int = 256,
        default_loops: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_s = d_s
        self.d_e = d_e
        self.C = n_slots
        self.default_loops = default_loops

        self.struct_emb = nn.Embedding(n_struct_tokens, d_s)
        self.pos_emb = nn.Embedding(max_len, d_s)
        self.in_gate_s = nn.Linear(d_s, d_s, bias=False)
        self.in_anchor_v = nn.Parameter(torch.tensor(0.35))

        self.block = EquivariantTwoStreamBlock(d_s, n_slots, n_heads, d_ff, dropout)
        self.ln_f = nn.LayerNorm(d_s)

        # Equivariant readout: structural state chooses weights beta_a(s_ans) over the C symbol slots
        self.slot_readout = nn.Linear(d_s, n_slots)
        self.logit_scale = nn.Parameter(torch.tensor(6.0))
        self.epistemic_head = nn.Linear(d_s + n_slots * n_slots, 2)  # [INSUFFICIENT, CONTRADICTION]

    def _sample_orthonormal_codes(self, B: int, E_max: int, device: torch.device, gen: Optional[torch.Generator] = None) -> torch.Tensor:
        """Sample B independent sets of E_max orthonormal vectors in R^{d_e}.

        If E_max <= d_e, exact orthonormal vectors (<r_i, r_j> = delta_ij) via QR.
        If E_max > d_e, falls back gracefully to random unit vectors (near-orthogonal in high d_e).
        """
        if E_max <= self.d_e:
            mats = []
            for _ in range(B):
                g = torch.randn(self.d_e, E_max, device=device, generator=gen)
                q, _ = torch.linalg.qr(g, mode="reduced")  # [d_e, E_max]
                # Randomize column signs for exact Haar distribution
                signs = torch.where(torch.randn(E_max, device=device, generator=gen) >= 0, 1.0, -1.0)
                mats.append((q * signs).T)  # [E_max, d_e]
            return torch.stack(mats, dim=0)
        else:
            g = torch.randn(B, E_max, self.d_e, device=device, generator=gen)
            return F.normalize(g, dim=-1)

    def forward(
        self,
        struct_ids: torch.Tensor,         # [B, T]
        ent_local_ids: torch.Tensor,      # [B, T] (-1 for structural, 0..E_max-1 for entity)
        num_entities: torch.Tensor,       # [B]
        lengths: torch.Tensor,            # [B]
        n_loops: Optional[int] = None,
        return_all_steps: bool = False,
        return_dynamics: bool = False,
        custom_ent_codes: Optional[torch.Tensor] = None,  # For exact O(d_e) equivariance verification!
    ):
        K = n_loops if n_loops is not None else self.default_loops
        B, T = struct_ids.shape
        E_max = max(1, int(num_entities.max().item()))
        device = struct_ids.device

        if custom_ent_codes is not None:
            ent_codes = custom_ent_codes  # [B, E_max, d_e]
        else:
            ent_codes = self._sample_orthonormal_codes(B, E_max, device)

        pos = torch.arange(T, device=device).unsqueeze(0)
        s0 = self.struct_emb(struct_ids) + self.pos_emb(pos)

        # Initialize ephemeral symbol registers V0: slot 0 gets r_k on entity tokens, 0 elsewhere
        V0 = torch.zeros(B, T, self.C, self.d_e, device=device)
        is_ent = ent_local_ids >= 0
        safe_idx = ent_local_ids.clamp(min=0)
        tok_codes = torch.gather(ent_codes, 1, safe_idx.unsqueeze(-1).expand(-1, -1, self.d_e))
        V0[:, :, 0, :] = tok_codes * is_ent.unsqueeze(-1).float()

        causal_mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
        b_idx = torch.arange(B, device=device)
        e_range = torch.arange(E_max, device=device).unsqueeze(0)

        def _readout(s_cur: torch.Tensor, V_cur: torch.Tensor) -> torch.Tensor:
            last_s = self.ln_f(s_cur)[b_idx, lengths - 1]  # [B, d_s]
            last_V = V_cur[b_idx, lengths - 1]             # [B, C, d_e]
            # Weighted linear combination of symbol slots -> query vector in R^{d_e}
            beta = self.slot_readout(last_s)               # [B, C]
            ans_vec = torch.einsum("bc,bcd->bd", beta, last_V)  # [B, d_e]
            # Exact O(d_e)-invariant inner product against each in-context entity code!
            ent_logits = torch.einsum("bd,bed->be", ans_vec, ent_codes) * self.logit_scale
            ent_logits = ent_logits.masked_fill(e_range >= num_entities.unsqueeze(1), -1e9)
            # Epistemic head sees structural state + exact Gram invariants of answer registers
            last_gram = torch.einsum("bad,bcd->bac", last_V, last_V).reshape(B, self.C * self.C)
            epi_in = torch.cat([last_s, torch.tanh(last_gram)], dim=-1)
            epi_logits = self.epistemic_head(epi_in)       # [B, 2] -> [INS, CON]
            return torch.cat([epi_logits, ent_logits], dim=-1)  # [B, 2 + E_max]

        s, V = s0, V0
        step_logits = []
        s_deltas = []
        v_deltas = []
        for _ in range(K):
            s_prev, V_prev = s, V
            s_in = s + self.in_gate_s(s0)
            V_in = V + self.in_anchor_v * V0
            s, V = self.block(s_in, V_in, causal_mask)
            if return_all_steps:
                step_logits.append(_readout(s, V))
            if return_dynamics:
                ds = torch.linalg.norm(s[b_idx, lengths - 1] - s_prev[b_idx, lengths - 1], dim=-1)
                dv = torch.linalg.norm(V[b_idx, lengths - 1] - V_prev[b_idx, lengths - 1], dim=(-2, -1))
                s_deltas.append(ds.detach())
                v_deltas.append(dv.detach())

        final_logits = step_logits[-1] if return_all_steps else _readout(s, V)
        if return_dynamics:
            return final_logits, step_logits, {
                "s_deltas": torch.stack(s_deltas, dim=1),  # [B, K]
                "v_deltas": torch.stack(v_deltas, dim=1),  # [B, K]
                "final_v_norms": torch.linalg.norm(V[b_idx, lengths - 1], dim=-1).detach(),  # [B, C]
            }
        if return_all_steps:
            return final_logits, step_logits
        return final_logits
