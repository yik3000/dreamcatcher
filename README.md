# Dreamcatcher — Neuron Activation Analysis

Analyze which neurons inside a language model activate most strongly for a given text input. This is a first step into "mechanistic interpretability" — understanding what a model is doing internally, not just what it outputs.

For each generation strategy (greedy, sampling, etc.), the script generates a completion, then runs MLP neuron analysis, attention head analysis, and causal intervention over the full completion. This means activation patterns reflect the actual tokens produced under each strategy — changing temperature or repetition penalty changes the completion, which changes what you see in the analysis.

Runs on CPU or NVIDIA GPU. GPU is recommended for larger models.

## Prerequisites

### All platforms

- [Docker Desktop](https://docs.docker.com/get-docker/) (Mac/Windows) or Docker Engine (Linux) with Docker Compose
- `make` — run `sudo apt-get install -y make` on WSL/Linux

### Windows WSL2 + NVIDIA GPU (RTX 4080 / CUDA)

On Windows, Docker containers access the GPU through WSL2. Complete these steps once before running the project.

**1. Install WSL2 and a Linux distro** (skip if already done)

In PowerShell (Admin):

```powershell
wsl --install
```

Restart when prompted. Ubuntu is installed by default.

**2. Install the NVIDIA driver on Windows** (not inside WSL)

Download and install from [nvidia.com/drivers](https://www.nvidia.com/Download/index.aspx). The driver bridges Windows and WSL2 — do not install a separate driver inside WSL.

**3. Install NVIDIA Container Toolkit inside WSL**

Open your WSL terminal and run:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
```

**4. Configure Docker to use the NVIDIA runtime**

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

**5. Verify GPU is accessible inside Docker**

```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

You should see your RTX 4080 listed. If this works, the project will use the GPU automatically.

## Usage

```bash
make setup   # download model (first time only, requires internet)
make run     # run analysis
make build   # rebuild image (only needed when requirements.txt changes)
```

### Run with different input

Pass `INPUT_TEXT` inline without editing any file:

```bash
INPUT_TEXT="The Eiffel Tower is located in" make run
```

Or edit `INPUT_TEXT` in `docker-compose.yml` to make it permanent.

### Check results

Open `output/results.json` — it contains one entry per generation config, each with the completion, top predictions, MLP neuron activations, attention head strengths, and intervention results.

## Configuration

### Environment variables (`docker-compose.yml`)

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_NAME` | `gpt2-medium` | Which model to load (must be downloaded first) |
| `INPUT_TEXT` | `The acronym OSI stands for` | Prompt to analyze |
| `TARGET_LAYER` | `5` | Which layer's MLP to zero out for the intervention |

### Generation configs (`analyze.py`)

The `configs` dict in `analyze.py` defines which generation strategies to run. Each key becomes a named entry in `results.json`. Edit freely — add, remove, or tune entries:

```python
configs = {
    "greedy": dict(
        greedy=True,
    ),
    "greedy_rep_penalty": dict(
        greedy=True,
        rep_penalty=1.3,     # penalize repeated tokens
    ),
    "sampling": dict(
        greedy=False,
        temperature=0.8,     # lower = more focused, higher = more random
        top_k_sample=50,     # only sample from top-50 tokens at each step
    ),
}
```

| Parameter | Description |
|-----------|-------------|
| `greedy` | `True` = always pick the most likely token; `False` = sample |
| `rep_penalty` | Penalize tokens already in the sequence (1.0 = off, 1.3 = moderate) |
| `temperature` | Scale logits before sampling — lower sharpens, higher flattens |
| `top_k_sample` | Restrict sampling to the top-k tokens at each step |
| `max_new_tokens` | Max tokens to generate (set at top of `analyze.py`) |

Because each config generates a different completion, the MLP and attention results will differ between configs — the analysis always runs over the full completion produced by that strategy.

## Understanding the Output

`results.json` has a `runs` object with one key per config:

```json
{
  "model": "gpt2-medium",
  "input_text": "The acronym OSI stands for",
  "target_layer": 5,
  "runs": {
    "greedy": {
      "completion": "The acronym OSI stands for Open Systems Interconnection...",
      "tokens": ["The", " acronym", " OSI", ...],
      "predictions": [{ "token": " the", "probability": 0.12 }, ...],
      "mlp_top_neurons": { "layer_0": [{ "neuron": 412, "max_activation": 8.3, ... }], ... },
      "attention_head_strength": { "layer_0": [{ "head": 3, "avg_strength": 1.42 }], ... },
      "intervention": {
        "zeroed_layer": 5,
        "kl_divergence": 0.312,
        "baseline_top_predictions": [...],
        "intervened_top_predictions": [...]
      }
    },
    "sampling": { ... }
  }
}
```

- **`completion`** — the full text (prompt + generated tokens) that was analyzed
- **`mlp_top_neurons`** — top-10 most activated MLP neurons per layer, with the token that triggered them
- **`attention_head_strength`** — attention heads ranked by average L2 norm (a measure of how strongly each head fired)
- **`intervention.kl_divergence`** — how much zeroing `TARGET_LAYER`'s MLP shifted the output distribution

**KL divergence** interpretation:

| KL | Meaning |
|----|---------|
| < 0.1 | Layer had negligible effect on this completion |
| 0.1 – 1.0 | Layer had a moderate effect |
| > 1.0 | Layer had a strong causal role |

## Compatible Models

| Model | Params | Size | Notes |
|-------|--------|------|-------|
| `gpt2` | 124M | ~500MB | Fastest, good for testing |
| `gpt2-medium` | 355M | ~1.5GB | Default |
| `gpt2-large` | 774M | ~3GB | Needs GPU for reasonable speed |
| `pythia-70m` | 70M | ~300MB | Smallest available |

With a GPU like the RTX 4080, larger models such as `gpt2-xl` (1.5B) and `pythia-1b` also become practical.

---

## Roadmap

- `circuitsvis` — circuit visualization
