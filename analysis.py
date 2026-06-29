"""
Core analysis functions used by analyze.py.
Each function takes an already-loaded model and returns plain data structures.
"""

import torch
import torch.nn.functional as F

def generate(model, input_text, max_new_tokens=30,
                temperature=1.0, top_k_sample=None, rep_penalty=1.0, greedy=True):
    """
    generate() with optional repetition penalty and temperature sampling.
    - greedy=True, rep_penalty=1.0  -> identical behavior to the original
    - greedy=True, rep_penalty=1.3  -> greedy but penalize repeats
    - greedy=False, temperature=0.8 -> sampling
    """
    ids = model.to_tokens(input_text)
    eos = model.tokenizer.eos_token_id

    for _ in range(max_new_tokens):
        logits = model(ids)[0, -1]  # [vocab]

        # --- repetition penalty (CTRL-style) ---
        if rep_penalty != 1.0:
            seen = ids[0].tolist()
            for tok in set(seen):
                if logits[tok] > 0:
                    logits[tok] /= rep_penalty
                else:
                    logits[tok] *= rep_penalty

        if greedy:
            next_token = logits.argmax()
        else:
            logits = logits / temperature
            if top_k_sample is not None:
                v, _ = torch.topk(logits, top_k_sample)
                logits[logits < v[-1]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)[0]

        next_token = next_token.view(1, 1)
        ids = torch.cat([ids, next_token], dim=-1)
        if next_token.item() == eos:
            break

    return model.to_string(ids[0])


def analyze_run(model, input_text, target_layer, top_k, max_new_tokens=30,
                greedy=True, temperature=1.0, top_k_sample=None, rep_penalty=1.0):
    """
    Full pipeline for one generation config:
      1. Generate completion with the given parameters
      2. Run run_with_cache on the full completion (prompt + generated tokens)
      3. Analyze MLP neurons and attention heads over all tokens
      4. Run causal intervention on the full completion

    Returns a dict with completion, tokens, predictions, mlp, attention, intervention.
    """
    completion = generate(model, input_text, max_new_tokens,
                          temperature=temperature, top_k_sample=top_k_sample,
                          rep_penalty=rep_penalty, greedy=greedy)

    logits, cache = model.run_with_cache(completion)
    tokens = model.to_str_tokens(completion)

    probs = logits[0, -1].softmax(dim=-1)
    top_probs, top_ids = probs.topk(top_k)
    predictions = [
        {"token": model.to_string(idx), "probability": round(prob.item(), 4)}
        for idx, prob in zip(top_ids, top_probs)
    ]

    mlp     = analyze_mlp(model, cache, tokens, top_k)
    attn    = analyze_attention(model, cache)
    intervened_predictions, kl = run_intervention(model, completion, target_layer, probs, top_k)

    return {
        "completion":   completion,
        "tokens":       tokens,
        "predictions":  predictions,
        "mlp_top_neurons":         mlp,
        "attention_head_strength": attn,
        "intervention": {
            "zeroed_layer":               target_layer,
            "kl_divergence":              kl,
            "baseline_top_predictions":   predictions,
            "intervened_top_predictions": intervened_predictions,
        },
    }


def analyze_mlp(model, cache, tokens, top_k):
    """
    Return the top-k most activated MLP neurons per layer.

    Each entry: {neuron, max_activation, position, token}
    """
    results = {}
    for layer in range(model.cfg.n_layers):
        activations = cache[f"blocks.{layer}.mlp.hook_post"][0]
        max_per_neuron, max_positions = activations.max(dim=0)
        top_values, top_indices = max_per_neuron.topk(top_k)

        layer_top = []
        for i in range(top_k):
            neuron_idx = top_indices[i].item()
            pos = max_positions[neuron_idx].item()
            layer_top.append({
                "neuron": neuron_idx,
                "max_activation": round(top_values[i].item(), 4),
                "position": pos,
                "token": tokens[pos] if pos < len(tokens) else "?",
            })
        results[f"layer_{layer}"] = layer_top
    return results


def analyze_attention(model, cache):
    """
    Return average L2 norm per attention head per layer, sorted by strength.

    Each entry: {head, avg_strength}
    """
    results = {}
    for layer in range(model.cfg.n_layers):
        activations = cache[f"blocks.{layer}.attn.hook_z"][0]
        avg_strength = activations.norm(dim=-1).mean(dim=0)
        heads = [
            {"head": h, "avg_strength": round(avg_strength[h].item(), 4)}
            for h in range(model.cfg.n_heads)
        ]
        heads.sort(key=lambda x: x["avg_strength"], reverse=True)
        results[f"layer_{layer}"] = heads
    return results


def run_intervention(model, input_text, target_layer, baseline_probs, top_k):
    """
    Zero the MLP output at target_layer and re-run the model.

    Returns (intervened_predictions, kl_divergence).
    intervened_predictions: list of {token, probability}
    kl_divergence: KL(baseline || intervened) — higher means layer mattered more
    """
    hook_name = f"blocks.{target_layer}.mlp.hook_post"
    intervened_logits = model.run_with_hooks(
        input_text,
        fwd_hooks=[(hook_name, lambda value, hook: torch.zeros_like(value))],
    )

    int_probs = intervened_logits[0, -1].softmax(dim=-1)
    top_probs, top_ids = int_probs.topk(top_k)
    predictions = [
        {"token": model.to_string(idx), "probability": round(prob.item(), 4)}
        for idx, prob in zip(top_ids, top_probs)
    ]

    kl = (baseline_probs * (baseline_probs.log() - int_probs.log())).sum().item()
    return predictions, round(kl, 6)
