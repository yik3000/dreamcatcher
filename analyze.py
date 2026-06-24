"""
Neuron Activation Analysis
===========================
Loads a language model and examines which "neurons" activate most strongly
when processing a given text input.

Neurons are like individual sensors — each one responds to different patterns
in the text. By finding which neurons fire strongest, we can start to understand
what the model is "paying attention to" internally.
"""

import json
import os

import torch
from transformer_lens import HookedTransformer

# ─── Configuration ───────────────────────────────────────────────────────────

model_name = os.environ.get("MODEL_NAME", "gpt2")
input_text = os.environ.get("INPUT_TEXT", "The capital of France is")
output_dir = os.environ.get("OUTPUT_DIR", "/output")
top_k = 10  # how many top neurons to report per layer

print(f"Model:  {model_name}")
print(f"Input:  '{input_text}'")
print(f"Output: {output_dir}/results.json")
print()

# ─── Load Model ──────────────────────────────────────────────────────────────
# HookedTransformer wraps a standard transformer model and adds "hooks" at
# every internal layer, letting us inspect activations as data flows through.

print("Loading model...")
model = HookedTransformer.from_pretrained(model_name)
print(f"  Layers: {model.cfg.n_layers}")
print(f"  Attention heads per layer: {model.cfg.n_heads}")
print(f"  MLP hidden size: {model.cfg.d_mlp}")
print(f"  Vocabulary size: {model.cfg.d_vocab}")
print()

# ─── Run Model & Capture Activations ─────────────────────────────────────────
# run_with_cache() passes the text through every layer and records the output
# of each internal component. Think of it like placing a sensor at every
# junction in a factory to see what each machine produces.

print("Running model and capturing activations...")
logits, cache = model.run_with_cache(input_text)

tokens = model.to_str_tokens(input_text)
print(f"  Tokens: {tokens}")

# Get the model's prediction (most likely next tokens)
top_predictions = 5
probs = logits[0, -1].softmax(dim=-1)
top_probs, top_indices = probs.topk(top_predictions)
predicted_tokens = [model.to_string(idx) for idx in top_indices]

print(f"\n  Model's top predictions for next token:")
for i, (token, prob) in enumerate(zip(predicted_tokens, top_probs)):
    print(f"    {i+1}. '{token}' ({prob:.1%})")

# Generate a full completion by repeatedly picking the most likely next token
max_new_tokens = 30
generated_ids = model.to_tokens(input_text)
for _ in range(max_new_tokens):
    out = model(generated_ids)
    next_token = out[0, -1].argmax(dim=-1, keepdim=True).unsqueeze(0)
    generated_ids = torch.cat([generated_ids, next_token], dim=-1)
    # Stop if the model produces an end-of-text token
    if next_token.item() == model.tokenizer.eos_token_id:
        break

generated_text = model.to_string(generated_ids[0])
print(f"\n  Full generation:")
print(f"    \"{generated_text}\"")
print()

# ─── Analyze MLP Neurons ─────────────────────────────────────────────────────
# Each layer has an MLP (multi-layer perceptron) block with thousands of neurons.
# These neurons store learned knowledge — some might activate for capital cities,
# others for code syntax, others for emotional words, etc.

print("Analyzing MLP neuron activations...")
print("=" * 60)

mlp_results = {}

for layer in range(model.cfg.n_layers):
    # hook_post = the output of each MLP neuron after the activation function
    # Shape: [batch=1, sequence_position, num_neurons]
    activation_key = f"blocks.{layer}.mlp.hook_post"
    activations = cache[activation_key][0]  # remove batch dimension

    # Find the maximum activation across all sequence positions for each neuron
    max_per_neuron, max_positions = activations.max(dim=0)

    # Get the top-K most activated neurons
    top_values, top_indices = max_per_neuron.topk(top_k)

    layer_top = []
    for i in range(top_k):
        neuron_idx = top_indices[i].item()
        max_val = top_values[i].item()
        pos = max_positions[neuron_idx].item()
        token_at_pos = tokens[pos] if pos < len(tokens) else "?"
        layer_top.append({
            "neuron": neuron_idx,
            "max_activation": round(max_val, 4),
            "position": pos,
            "token": token_at_pos,
        })

    mlp_results[f"layer_{layer}"] = layer_top

    # Print summary for this layer
    top_neuron = layer_top[0]
    print(f"  Layer {layer:2d}: top neuron #{top_neuron['neuron']:4d} "
          f"(activation={top_neuron['max_activation']:7.3f}) "
          f"at token '{top_neuron['token']}'")

print()

# ─── Analyze Attention Heads ─────────────────────────────────────────────────
# Attention heads decide "which words should influence which other words."
# Each head learns a different relationship pattern (e.g., subject-verb,
# adjective-noun, or positional patterns).

print("Analyzing attention head activations...")
print("=" * 60)

attn_results = {}

for layer in range(model.cfg.n_layers):
    # hook_z = output of each attention head (before combining into residual stream)
    # Shape: [batch=1, sequence_position, num_heads, head_dimension]
    activation_key = f"blocks.{layer}.attn.hook_z"
    activations = cache[activation_key][0]  # remove batch dimension

    # Compute the L2 norm per head (a measure of how "strongly" each head fires)
    # Shape after norm: [sequence_position, num_heads]
    head_norms = activations.norm(dim=-1)

    # Average across sequence positions to get one score per head
    avg_head_strength = head_norms.mean(dim=0)

    layer_heads = []
    for head in range(model.cfg.n_heads):
        layer_heads.append({
            "head": head,
            "avg_strength": round(avg_head_strength[head].item(), 4),
        })

    # Sort by strength
    layer_heads.sort(key=lambda x: x["avg_strength"], reverse=True)
    attn_results[f"layer_{layer}"] = layer_heads

    top_head = layer_heads[0]
    print(f"  Layer {layer:2d}: strongest head #{top_head['head']} "
          f"(avg_strength={top_head['avg_strength']:.3f})")

print()

# ─── Save Results ────────────────────────────────────────────────────────────

predictions = [
    {"token": tok, "probability": round(prob.item(), 4)}
    for tok, prob in zip(predicted_tokens, top_probs)
]

results = {
    "model": model_name,
    "input_text": input_text,
    "tokens": tokens,
    "generated_text": generated_text,
    "predictions": predictions,
    "mlp_top_neurons": mlp_results,
    "attention_head_strength": attn_results,
}

os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "results.json")

with open(output_path, "w") as f:
    json.dump(results, f, indent=2)

print(f"Results saved to {output_path}")
print("Done!")
