"""
Neuron Activation Analysis
===========================
For each generation config, generates a completion then analyzes MLP neurons,
attention heads, and causal intervention over the full completion.
This means the activation analysis reflects the actual tokens the model produced
under each strategy — changing temperature or rep_penalty changes the completion,
which changes what MLP and attention patterns you see.

Edit the Configuration section below, or override model/input via environment variables.
"""

import json
import os

from transformer_lens import HookedTransformer

from analysis import analyze_run

# ─── Configuration ───────────────────────────────────────────────────────────

model_name   = os.environ.get("MODEL_NAME",    "gpt2-medium")
input_text   = os.environ.get("INPUT_TEXT",    "The acronym OSI stands for")
output_dir   = os.environ.get("OUTPUT_DIR",    "/output")
target_layer = int(os.environ.get("TARGET_LAYER", "5"))
top_k          = 10
max_new_tokens = 30

# Each entry defines one generation strategy to analyze.
# Keys map to the output JSON — add, remove, or edit freely.
configs = {
    '''
    "greedy": dict(
        greedy=True,
    ),
    "sampling": dict(
        greedy=False,
        temperature=0.8,
        top_k_sample=50,
    ),
    '''
    "greedy_rep_penalty": dict(
        greedy=True,
        rep_penalty=1.3,
    ),
}

# ─── Setup ───────────────────────────────────────────────────────────────────

print(f"Model:        {model_name}")
print(f"Input:        '{input_text}'")
print(f"Target layer: {target_layer}  (MLP will be zeroed for intervention)")
print(f"Configs:      {list(configs.keys())}")
print(f"Output:       {output_dir}/results.json")
print()

print("Loading model...")
model = HookedTransformer.from_pretrained(model_name)
print(f"  Layers: {model.cfg.n_layers}  |  Heads: {model.cfg.n_heads}  |  MLP size: {model.cfg.d_mlp}")
print()

# ─── Run Each Config ─────────────────────────────────────────────────────────

results = {}

for name, params in configs.items():
    print(f"── {name} {'─' * (54 - len(name))}")
    run = analyze_run(model, input_text, target_layer, top_k, max_new_tokens, **params)

    print(f"  Completion: \"{run['completion']}\"")
    print(f"  Tokens:     {run['tokens']}")

    print(f"  Top next-token predictions:")
    for i, p in enumerate(run["predictions"][:5]):
        print(f"    {i+1}. '{p['token']}' ({p['probability']:.1%})")

    print(f"  MLP — top neuron per layer (first 3):")
    for layer, neurons in list(run["mlp_top_neurons"].items())[:3]:
        n = neurons[0]
        print(f"    {layer}: neuron #{n['neuron']:4d}  activation={n['max_activation']:7.3f}  token='{n['token']}'")

    print(f"  Attention — strongest head per layer (first 3):")
    for layer, heads in list(run["attention_head_strength"].items())[:3]:
        h = heads[0]
        print(f"    {layer}: head #{h['head']}  avg_strength={h['avg_strength']:.3f}")

    kl = run["intervention"]["kl_divergence"]
    print(f"  Intervention KL (layer {target_layer}): {kl:.4f}", end="  ")
    if kl < 0.1:
        print("(negligible)")
    elif kl < 1.0:
        print("(moderate)")
    else:
        print("(strong causal role)")

    print()
    results[name] = run

# ─── Save Results ─────────────────────────────────────────────────────────────

output = {
    "model":        model_name,
    "input_text":   input_text,
    "target_layer": target_layer,
    "runs":         results,
}

os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "results.json")
with open(output_path, "w") as f:
    json.dump(output, f, indent=2)

print(f"Results saved to {output_path}")
print("Done!")
