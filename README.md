# Dreamcatcher — Neuron Activation Analysis

Analyze which neurons inside a language model activate most strongly for a given text input. This is a first step into "mechanistic interpretability" — understanding what a model is doing internally, not just what it outputs.

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and Docker Compose installed
- No Python or other dependencies needed on your host machine

## Usage

### 1. Download a model (one-time, requires internet)

```bash
docker compose run --rm download
```

This downloads `gpt2-medium` (~1.5GB) into the `./models/` folder. You only need to run this once.

To download a different model:

```bash
MODEL_NAME=gpt2 docker compose run --rm download
```

### 2. Run the analysis

```bash
docker compose up --build
```

### 3. Check results

Open `output/results.json` — it contains the top-10 most active neurons per layer and attention head strengths.

### 4. Analyze different text

Change the `INPUT_TEXT` in `docker-compose.yml` and re-run:

```bash
docker compose up
```

## Configuration

Edit `docker-compose.yml` environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_NAME` | `gpt2-medium` | Which model to load (must be downloaded first) |
| `INPUT_TEXT` | `The capital of France is` | Text to analyze |

## Compatible Models

Small models that work well on CPU:

- `gpt2` — 124M params, ~500MB, fastest
- `gpt2-medium` — 355M params, ~1.5GB
- `gpt2-large` — 774M params, ~3GB
- `pythia-70m` — 70M params, ~300MB, smallest

## GPU Support (Optional)

Replace the first line in `Dockerfile`:

```dockerfile
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime
```

And remove the `--index-url` lines from `requirements.txt` (use the default PyTorch with CUDA).

## Understanding the Output

- **MLP neurons**: Each neuron is a "feature detector." A neuron with high activation for a specific token has learned to recognize something about that token's context.
- **Attention heads**: Each head learns a different relationship pattern between words (e.g., "look at the previous noun" or "look at the sentence start").



# to be added. 

using nnsight to interfere
using cricuitsVis to visuzlize 




