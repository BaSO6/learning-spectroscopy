import math
import torch
import torch.nn.functional as F

class SimpleUTCache:
    """
    Lightweight, 100% differentiable UniversalTransformerCache compatible with transformers 4.55.0.
    Does not inherit from Cache (avoiding read-only key_cache property in 4.55.0);
    OuroModel's needs_universal_cache returns False for non-Cache objects and uses it directly.
    """
    def __init__(self, max_cache_size=None):
        self.key_cache = []
        self.value_cache = []
        self.max_cache_size = max_cache_size
        self.is_compileable = False

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx=0):
        if layer_idx < 0 or len(self.key_cache) <= layer_idx or self.key_cache[layer_idx] is None:
            return 0
        return self.key_cache[layer_idx].shape[2]

    def get_max_cache_shape(self):
        return None

    def get_mask_sizes(self, cache_position, layer_idx=0):
        kv_length = self.get_seq_length(layer_idx) + cache_position.shape[0]
        return kv_length, 0

def aggregate_prefix_cache(past_key_values, num_layers: int, num_ut: int, kv_mode: str):
    new_cache = SimpleUTCache(max_cache_size=num_layers * num_ut)
    new_cache.key_cache = [None] * (num_layers * num_ut)
    new_cache.value_cache = [None] * (num_layers * num_ut)

    if kv_mode == 'full':
        for idx in range(num_layers * num_ut):
            new_cache.key_cache[idx] = past_key_values.key_cache[idx]
            new_cache.value_cache[idx] = past_key_values.value_cache[idx]
        return new_cache

    for l in range(num_layers):
        ks = [past_key_values.key_cache[r * num_layers + l] for r in range(num_ut)]
        vs = [past_key_values.value_cache[r * num_layers + l] for r in range(num_ut)]
        if kv_mode == 'mean_kv':
            k_bar = torch.stack(ks, dim=0).mean(dim=0)
            v_bar = torch.stack(vs, dim=0).mean(dim=0)
            for r in range(num_ut):
                new_cache.key_cache[r * num_layers + l] = k_bar
                new_cache.value_cache[r * num_layers + l] = v_bar
        elif kv_mode == 'share_last_v':
            v_last = vs[-1]
            for r in range(num_ut):
                new_cache.key_cache[r * num_layers + l] = ks[r]
                new_cache.value_cache[r * num_layers + l] = v_last
        elif kv_mode == 'share_last_k':
            k_last = ks[-1]
            for r in range(num_ut):
                new_cache.key_cache[r * num_layers + l] = k_last
                new_cache.value_cache[r * num_layers + l] = vs[r]
        else:
            raise ValueError(f'Unknown kv_mode: {kv_mode}')
    return new_cache

def forward_prefix_query(model, prefix_ids, query_ids, kv_mode='full', exit_step=None):
    num_layers = model.config.num_hidden_layers
    num_ut = getattr(model.config, 'total_ut_steps', 4)
    if exit_step is None:
        exit_step = num_ut - 1

    # Stage 1: Prefix
    prefix_cache = SimpleUTCache(max_cache_size=num_layers * num_ut)
    p_out, _, _ = model.model(input_ids=prefix_ids, past_key_values=prefix_cache, use_cache=True)
    agg_cache = aggregate_prefix_cache(p_out.past_key_values, num_layers, num_ut, kv_mode)

    # Stage 2: Query
    P = prefix_ids.shape[1]
    Q = query_ids.shape[1]
    cache_position = torch.arange(P, P + Q, device=query_ids.device, dtype=torch.long)
    position_ids = cache_position.unsqueeze(0).expand(query_ids.shape[0], -1)
    _, q_hidden_list, _ = model.model(
        input_ids=query_ids,
        past_key_values=agg_cache,
        use_cache=True,
        cache_position=cache_position,
        position_ids=position_ids,
    )
    final_hidden = q_hidden_list[exit_step]
    logits = model.lm_head(final_hidden)
    return logits

@torch.no_grad()
def score_dual_track(logits_1d: torch.Tensor, buckets: dict, valid_token_ids: list, top_k: int = 20):
    probs = F.softmax(logits_1d.float(), dim=-1)
    top_vals, top_idx = torch.topk(probs, k=top_k)
    top_vals_list = top_vals.tolist()
    top_idx_list = top_idx.tolist()
    topk_map = dict(zip(top_idx_list, top_vals_list))

    tau = float(top_vals_list[-1])
    mu = float(max(0.0, 1.0 - sum(top_vals_list)))
    u_k = min(tau, mu)

    keys = list(buckets.keys())
    primary_key = keys[1]

    full_b = {}
    for k, tid in buckets.items():
        full_b[k] = float(probs[tid].item()) if tid >= 0 else 0.0
    valid_mass_full = float(probs[valid_token_ids].sum().item())
    core_ids = {tid for tid in buckets.values() if tid >= 0}
    other_valid_ids = [tid for tid in valid_token_ids if tid not in core_ids]
    full_b['other_valid'] = float(probs[other_valid_ids].sum().item()) if other_valid_ids else 0.0
    full_b['invalid'] = float(max(0.0, 1.0 - valid_mass_full))
    s_full = full_b['correct'] - full_b[primary_key]
    p_c = max(full_b['correct'], 1e-12)
    p_p = max(full_b[primary_key], 1e-12)
    log_odds_full = math.log(p_c / p_p)
    top1_id = top_idx_list[0]
    exact_match = int(top1_id == buckets['correct'])

    topk_b = {}
    in_topk = {}
    for k, tid in buckets.items():
        if tid in topk_map:
            topk_b[k] = [topk_map[tid], topk_map[tid]]
            in_topk[k] = True
        else:
            topk_b[k] = [0.0, u_k]
            in_topk[k] = False

    c_lo, c_hi = topk_b['correct']
    p_lo, p_hi = topk_b[primary_key]
    s_lo = c_lo - p_hi
    s_hi = c_hi - p_lo
    both_in_topk = in_topk['correct'] and in_topk[primary_key]
    log_odds_topk = math.log(max(c_lo, 1e-12) / max(p_lo, 1e-12)) if both_in_topk else None

    valid_in_topk_mass = sum(topk_map[tid] for tid in valid_token_ids if tid in topk_map)
    valid_missing_cnt = sum(1 for tid in valid_token_ids if tid not in topk_map)
    valid_mass_topk_bounds = [valid_in_topk_mass, min(1.0, valid_in_topk_mass + valid_missing_cnt * u_k)]

    return {
        'full_track': {
            'buckets': full_b,
            'valid_mass': valid_mass_full,
            'S': s_full,
            'log_odds': log_odds_full,
            'exact_match': exact_match,
        },
        'topk_track': {
            'K': top_k,
            'tau': tau,
            'mu': mu,
            'u_k': u_k,
            'buckets_bounds': topk_b,
            'in_topk': in_topk,
            'both_core_in_topk': both_in_topk,
            'S_bounds': [s_lo, s_hi],
            'S_mid': 0.5 * (s_lo + s_hi),
            'log_odds_exact': log_odds_topk,
            'valid_mass_bounds': valid_mass_topk_bounds,
            'top1_is_correct': exact_match,
            'top1_is_primary_confounder': int(top1_id == buckets[primary_key]),
            'top1_is_valid': int(top1_id in valid_token_ids),
        },
    }

def forward_prefix_query_batched(model, prefix_ids, prefix_mask, query_ids, query_mask, kv_mode='full', exit_step=None):
    """
    Left-padded prefix + right-padded query two-stage forward pass with exact RoPE position_ids
    and attention_mask, supporting batch_size > 1 with identical semantics to batch_size = 1.
    Returns logits of shape (B, Q_len, V).
    """
    num_layers = model.config.num_hidden_layers
    num_ut = getattr(model.config, 'total_ut_steps', 4)
    if exit_step is None:
        exit_step = num_ut - 1

    B, P = prefix_ids.shape
    Q = query_ids.shape[1]
    device = prefix_ids.device

    # Stage 1: Prefix (left-padded)
    p_pos = (prefix_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
    prefix_cache = SimpleUTCache(max_cache_size=num_layers * num_ut)
    p_out, _, _ = model.model(
        input_ids=prefix_ids,
        attention_mask=prefix_mask,
        position_ids=p_pos,
        past_key_values=prefix_cache,
        use_cache=True,
    )
    agg_cache = aggregate_prefix_cache(p_out.past_key_values, num_layers, num_ut, kv_mode)

    # Stage 2: Query (right-padded), attending to full [prefix_mask, query_mask]
    full_mask = torch.cat([prefix_mask, query_mask], dim=1)
    p_lens = prefix_mask.long().sum(dim=-1, keepdim=True)  # (B, 1)
    q_offsets = torch.arange(Q, device=device, dtype=torch.long).unsqueeze(0)
    q_pos = p_lens + q_offsets
    cache_position = torch.arange(P, P + Q, device=device, dtype=torch.long)

    _, q_hidden_list, _ = model.model(
        input_ids=query_ids,
        attention_mask=full_mask,
        position_ids=q_pos,
        past_key_values=agg_cache,
        use_cache=True,
        cache_position=cache_position,
    )
    return model.lm_head(q_hidden_list[exit_step])
