"""
Download a model to ./models/ so it can be mounted into Docker.

Run this script ONCE on your host machine (requires internet).
After this, the Docker container can run fully offline.

Usage:
    pip install transformer_lens
    python download_model.py
    python download_model.py gpt2-medium   # for a larger model
"""

import os
import sys

os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

from transformer_lens import HookedTransformer

model_name = sys.argv[1] if len(sys.argv) > 1 else "gpt2"

print(f"Downloading '{model_name}' to ./models/")
print("This may take a few minutes on first run...\n")

model = HookedTransformer.from_pretrained(model_name)

print(f"\nDone! Model '{model_name}' is now cached in ./models/")
print("You can now run: docker compose up --build")
