"""Train the Muse Glimmer 1.5 DFlash2 assistant against frozen target features.

Each record starts at position zero. Tap order is the output of zero-based
target blocks 1, 13, 25, 37, 49 (the inputs to 2, 14, 26, 38, 50 in Blood).
Only features strictly before an anchor participate in that block's attention.
The anchor is visible as a token, all other block inputs are mask embeddings.
"""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open


H, FF, D, Q, KV = 6656, 19968, 128, 32, 8
TAPS = (2, 14, 26, 38, 50)
VOCAB, MASK, WINDOW = 202048, 201818, 2048
GROUP, RANK, TOPK = 16, 256, 16


class _Linear(nn.Linear):
    """Keep AdamW master weights in FP32 only for the trainable submodules."""

    def __init__(self, n_in, n_out):
        super().__init__(n_in, n_out, bias=False, device="meta", dtype=torch.bfloat16)

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


class _Norm(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, device="meta"))

    def forward(self, x):
        return F.rms_norm(x.float(), (x.size(-1),), self.weight.float(), 1e-5).to(x.dtype)


def _rotate(x, trig):
    # NeoX half-split RoPE. The drafter uses a different layout than the target.
    cos, sin = trig
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class _Conv(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_kernel = nn.Parameter(torch.empty(2, 2, H, device="meta"))
        self.kernel_projection = _Linear(H, 4 * (H // GROUP))

    def coefficients(self, normed):
        # [batch, token, input/output, current/previous, group, 1]
        return self.kernel_projection(normed).unflatten(-1, (2, 2, H // GROUP, 1))

    def forward(self, x, coeff, side):
        base = self.base_kernel[side].to(x.dtype).reshape(2, H // GROUP, GROUP)
        current, previous = (coeff[:, :, side] + base).flatten(-2).unbind(2)
        # Left pad each block separately. Dynamic coefficients belong to the
        # destination position even for the previous-token term.
        return x * current + F.pad(x[:, :-1], (0, 0, 1, 0)) * previous


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = _Linear(H, Q * D)
        self.k_proj = _Linear(H, KV * D)
        self.v_proj = _Linear(H, KV * D)
        self.o_proj = _Linear(Q * D, H)
        self.q_norm = _Norm(D)
        self.k_norm = _Norm(D)

    def _kv(self, x, trig):
        k = self.k_norm(self.k_proj(x).unflatten(-1, (KV, D)))
        v = self.v_proj(x).unflatten(-1, (KV, D))
        return _rotate(k, trig), v

    def forward(self, x, context, prefix_idx, prefix_trig, block_trig, mask):
        b, n = x.shape[:2]
        q = _rotate(self.q_norm(self.q_proj(x).unflatten(-1, (Q, D))), block_trig)
        # Each distinct committed row is projected only once per record, even
        # when many overlapping training blocks use it.
        old_k, old_v = self._kv(context, prefix_trig)
        if False:
            k,v=old_k[prefix_idx].transpose(1,2),old_v[prefix_idx].transpose(1,2)
        elif getattr(self,'prefix',False):
            k,v=old_k[prefix_idx].transpose(1,2),old_v[prefix_idx].transpose(1,2)
            mask=mask[...,:-n].contiguous()
        else:
            new_k, new_v = self._kv(x, block_trig)
            k = torch.cat((old_k[prefix_idx], new_k), 1).transpose(1, 2)
            v = torch.cat((old_v[prefix_idx], new_v), 1).transpose(1, 2)
        # Pack each GQA group into the query sequence. This keeps only eight
        # KV heads and permits fused SDPA with an explicit noncausal SWA mask.
        q = q.view(b, n, KV, Q // KV, D).transpose(1, 2).reshape(b, KV, n * (Q // KV), D)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        a = a.reshape(b, KV, n, Q // KV, D).transpose(1, 2).reshape(b, n, Q * D)
        return self.o_proj(a)


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = _Linear(H, FF)
        self.up_proj = _Linear(H, FF)
        self.down_proj = _Linear(FF, H)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = _Norm(H)
        self.attention_conv = _Conv()
        self.self_attn = _Attention()
        self.post_attention_layernorm = _Norm(H)
        self.mlp_conv = _Conv()
        self.mlp = _MLP()

    def forward(self, x, context, prefix_idx, prefix_trig, block_trig, mask):
        y = self.input_layernorm(x)
        c = self.attention_conv.coefficients(y)
        y = self.attention_conv(y, c, 0)
        y = self.self_attn(y, context, prefix_idx, prefix_trig, block_trig, mask)
        x = x + self.attention_conv(y, c, 1)
        if getattr(self,"skip_ffn",False): return x
        y = self.post_attention_layernorm(x)
        c = self.mlp_conv.coefficients(y)
        y = self.mlp(self.mlp_conv(y, c, 0))
        return x + self.mlp_conv(y, c, 1)


class _Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_projection = _Linear(H, RANK)
        self.predecessor_codebook = nn.Parameter(torch.empty(VOCAB, RANK, device="meta"))
        self.successor_codebook = nn.Parameter(torch.empty(VOCAB, RANK, device="meta"))

    def forward(self, hidden, previous, candidates, unary):
        gate = self.hidden_projection(hidden).float()
        pred = self.predecessor_codebook[previous].float()
        succ = self.successor_codebook[candidates].float()
        return unary + (succ * (gate * pred).unsqueeze(-2)).sum(-1)


class Draft(nn.Module):
    """The official BF16 checkpoint owns no token embeddings or classifier.

    Pass the shared target tables on the intended compute device. Call
    configure before constructing the optimizer. All trainable_state keys
    match Meta's original safetensors, including the unadorned codebook names.
    """

    def __init__(self, weights_path, embedding, head, block_size, *,
                 context=2047, gradient_checkpointing=True, logit_chunk=192):
        super().__init__()
        if block_size not in (16, 24, 32):
            raise ValueError("DFlash2 block size must be 16, 24, or 32")
        if not 1 <= context <= WINDOW or logit_chunk < 1:
            raise ValueError("Expected a positive logit chunk and a prefix limit in [1,2048]")
        if embedding.device != head.device or any(
            t.shape != (VOCAB, H) or t.dtype != torch.bfloat16 for t in (embedding, head)
        ):
            raise ValueError("Expected two colocated BF16 target tables [202048,6656]")
        self.block_size = block_size
        self.context = min(context, WINDOW - 1)
        self.fc = _Linear(len(TAPS) * H, H)
        self.hidden_norm = _Norm(H)
        self.layers = nn.ModuleList(_Layer() for _ in TAPS)
        self.norm = _Norm(H)
        self.candidate_selector = _Selector()
        device = embedding.device
        with safe_open(str(weights_path), framework="pt", device="cpu") as f:
            state = {name: f.get_tensor(name).to(device) for name in f.keys()}
        if any(t.dtype != torch.bfloat16 and not (t.dtype == torch.float32 and (t.ndim == 1 or k.endswith(".base_kernel"))) for k,t in state.items()):
            raise ValueError("Expected BF16 matrices and BF16 or float32 norms and convolution bases")
        self.load_state_dict(state, strict=True, assign=True)
        self.requires_grad_(False)
        self.register_buffer("embedding", embedding.detach(), persistent=False)
        self.register_buffer("head", head.detach(), persistent=False)
        freq = 500000.0 ** (-torch.arange(0, D, 2, dtype=torch.float32, device=device) / D)
        self.register_buffer("inv_freq", freq, persistent=False)
        self.gradient_checkpointing = gradient_checkpointing
        self.logit_chunk = logit_chunk

    def configure(self, profile="small"):
        """Return FP32 optimizer parameters. The two shared tables are always frozen.

        selector trains the projection alone, tiny also trains the static
        kernels and noise-stream norms. conv trains static and dynamic filters.
        small combines these three sets and leaves the prefix projections frozen.
        selector_all adds both large codebooks to selector. Full needs more VRAM.
        """
        if profile not in ("selector", "selector_all", "tiny", "small", "conv", "full", "default"):
            raise ValueError(f"Unknown DFlash2 training profile {profile!r}")
        params = []
        for name, p in self.named_parameters():
            projection = name == "candidate_selector.hidden_projection.weight"
            conv = "_conv." in name
            norm = name == "norm.weight" or "layernorm.weight" in name or ".q_norm." in name
            tiny = projection or norm or name.endswith(".base_kernel")
            active = (
                profile == "full"
                or (profile in ("small", "default") and (tiny or conv))
                or (profile == "tiny" and tiny)
                or (profile == "conv" and conv)
                or (profile == "selector" and projection)
                or (profile == "selector_all" and name.startswith("candidate_selector."))
            )
            p.grad = None
            p.requires_grad_(active)
            p.data = p.data.to(torch.float32 if active else torch.bfloat16)
            if active:
                params.append(p)
        return params

    def trainable_state(self):
        return {name: param.detach() for name, param in self.named_parameters() if param.requires_grad}

    def _trig(self, positions):
        theta = positions.float()[..., None, None] * self.inv_freq
        return theta.cos(), theta.sin()

    def _vocab(self, hidden, labels, prev, slot):
        # No target-only 0.196 multiplier or tanh cap on Glimmer's DFlash2
        # unary scores. The trained pair correction is added in this scale.
        logits = F.linear(hidden, self.head).float()
        if hasattr(self,'neo_ab'):
            h=self.candidate_selector
            gate=h.hidden_projection(hidden).float()
            a,b=self.neo_ab[:,slot]
            cond=(a[:,None]*gate+b[:,None])*h.predecessor_codebook[prev].float()
            logits=logits+F.linear(cond.bfloat16(),h.successor_codebook.bfloat16()).float()
        unary, ids = logits.topk(TOPK, dim=-1)
        return F.cross_entropy(logits, labels, reduction="none"), unary, ids

    def _run(self, fn, *args):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        return fn(*args)

    def loss(self, features, tokens, starts):
        """Mean token CE plus conditional selector CE and detached scalar metrics.

        starts contains absolute positions of known anchors, each followed by
        block_size-1 labels. No labels are supplied to the noncausal block.
        features can be raw tap rows or frozen, bias-free fc projections
        [T, 6656] before hidden_norm. Context caps the prior rows per anchor.
        """
        n, t, device = self.block_size, tokens.numel(), self.embedding.device
        if tokens.ndim != 1 or starts.ndim != 1 or starts.numel() == 0:
            raise ValueError("Expected one token sequence and nonempty anchor vector")
        projected = features.shape == (t, H)
        if not projected and features.shape not in ((t, len(TAPS), H), (t, len(TAPS) * H)):
            raise ValueError("Expected five target taps or one fc projection per token")
        if projected and self.fc.weight.requires_grad:
            raise ValueError("Training fc requires unprojected target features")
        tokens = tokens.to(device=device, dtype=torch.long)
        starts = starts.to(device=device, dtype=torch.long)
        lo, hi = torch.stack(torch.aminmax(starts)).tolist()
        if lo < 0 or hi + n > t:
            raise ValueError("Anchor or training labels fall outside the record")
        # Encode the shared context once. Clip before transferring a long CPU
        # record. Leading padding rounds the SDPA key width to a multiple of 8.
        first = max(0, lo - self.context)
        rows = features[first:hi].detach().to(device=device, dtype=torch.bfloat16)
        if not projected:
            rows = self.fc(rows.reshape(hi - first, H * len(TAPS)))
        def mix(raw):
            blend=(raw.float()*self.neo_mix[0,:9].softmax(0)[None,:,None]).sum(1)
            return F.rms_norm(blend,(H,),eps=1e-5)*self.neo_gain
        raw,rx,rt,depth=self.record
        rows=rows.float()+mix(raw[first:hi])
        if rx is not None:
            reject=rx.float()+mix(rt)
            rows=torch.cat([rows,reject],0)
        context=self.hidden_norm(rows.bfloat16())
        prefix_trig = self._trig(torch.arange(first, hi, device=device))
        if rx is not None:
            prefix_trig=self._trig(torch.cat([torch.arange(first,hi,device=device),depth.clamp_min(0).flatten()]))
        width = (min(self.context, hi) + 7) // 8 * 8
        prefix_pos = starts[:, None] + torch.arange(-width, 0, device=device)
        prefix_idx = (prefix_pos - first).clamp_min(0)
        block_pos = starts[:, None] + torch.arange(n, device=device)
        block_trig = self._trig(block_pos)
        # Every query sees the complete noise block. Each query also has its
        # own left boundary for the sliding prefix, measured in absolute time.
        left = torch.maximum(block_pos - WINDOW + 1, starts[:, None] - self.context)
        visible = prefix_pos[:, None, :] >= left.clamp_min(0)[:, :, None]
        visible = F.pad(visible, (0, n), value=True).repeat_interleave(Q // KV, dim=1)
        mask = torch.zeros_like(visible, dtype=torch.bfloat16).masked_fill_(~visible, -torch.inf)[:, None]

        if rx is not None:
            prefix_idx=torch.cat([prefix_idx,hi-first+torch.arange(depth.numel(),device=device).reshape_as(depth)],1)
            mask[..., -n:]=torch.where(depth[:,None,None,:]>=0,-2.5,-torch.inf)
            mask=F.pad(mask,(0,n),value=0.)
        truth = tokens[block_pos]
        noise = torch.full_like(truth, MASK)
        noise[:, 0] = truth[:, 0]
        x = self.embedding[noise]
        for layer in self.layers:
            x = self._run(layer, x, context, prefix_idx, prefix_trig, block_trig, mask)
        hidden = self.norm(x[:, 1:]).reshape(-1, H)
        labels = truth[:, 1:].reshape(-1)
        previous = truth[:, :-1].reshape(-1)
        pieces=[self._run(self._vocab,*chunk) for chunk in zip(*(v.split(self.logit_chunk) for v in (hidden,labels,previous,torch.arange(len(previous),device=device)%15)))]
        ce,unary,candidates=zip(*pieces)
        ce_per_token=torch.cat(ce)
        ce=ce_per_token.mean()
        candidates=torch.cat(candidates)
        scores=torch.cat(unary) if hasattr(self,'neo_ab') else self.candidate_selector(hidden,previous,candidates,torch.cat(unary))
        hit = candidates == labels[:, None]
        eligible = hit.any(dim=-1)
        # Outside top K the token CE still supplies a gradient. Do not teach
        # the reranker an arbitrary rank or insert a ground-truth candidate.
        sel = F.cross_entropy(scores, hit.long().argmax(-1), reduction="none")
        selector = (sel * eligible).sum() / eligible.sum().clamp_min(1)
        loss = ce + selector
        correct = hit.gather(1, scores.argmax(-1, keepdim=True)).view(-1, n - 1)
        hard_prefix = correct.float().cumprod(1)
        budget = 15 if n == 24 else n - 1
        if self.training:
            # The verifier only sees the path until the first miss. Keep some
            # all-position CE so a miss outside top K still has a gradient.
            # The current input includes the anchor. Position zero is always
            # reachable, and the first miss itself is part of the update.
            reach = F.pad(hard_prefix[:, :-1], (1, 0), value=1.)[:, :budget]
            guided = (ce_per_token + sel * eligible).view(-1, n - 1)[:, :budget]
            path_ce = (guided * reach).sum() / reach.sum().clamp_min(1)

            # Smooth the greedy winner boundary and maximize the sum of
            # survival probabilities. Exclude missing labels, never insert
            # them into the selector. Accumulate log probabilities in FP32.
            truth_score = scores.gather(1,hit.long().argmax(-1,keepdim=True)).flatten()
            rival = scores.masked_fill(hit, -torch.inf).amax(dim=1)
            margin = (truth_score - rival).masked_fill(~eligible, -80.)
            logp = F.logsigmoid(margin / (0.45 if n == 32 else 0.70))
            survival = logp.view(-1,n-1)[:, :budget].cumsum(1).exp().sum(1).mean()
            # Conservative reset on 16, capped 24, full-length 32.
            guided_weight, reward = {16:(.42,.12),24:(.55,.22),32:(.35,.35)}[n]
            loss = (1.-guided_weight)*loss + guided_weight*path_ce - reward*survival
        with torch.no_grad():
            # Teacher-conditioned selector decisions coincide with the actual
            # greedy path up to and including its first error. Only that prefix
            # contributes to accepted length. The verifier adds one bonus token.
            accepted = hard_prefix.sum(1).mean()
            metrics = {
                "loss": loss.detach(), "ce": ce.detach(), "selector": selector.detach(),
                "top1": correct.float().mean(), "first": correct[:, 0].float().mean(),
                "topk": eligible.float().mean(), "raw_top1": hit[:, 0].float().mean(),
                "accepted": accepted, "accept_len": accepted + 1,
                "accept15": hard_prefix[:, :15].sum(1).mean() + 1,
            }
            if self.training:
                metrics.update(path_ce=path_ce.detach(),soft_prefix=survival.detach())
        return loss, metrics
