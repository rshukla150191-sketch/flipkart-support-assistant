"""
PLACEHOLDER ONLY -- for exercising Part 3's agent wiring in an offline sandbox
that cannot reach the internet to download Fashion-MNIST.

This does NOT satisfy Part 2 Task 8 on its own. Before final submission, run
train_eval.py (which requires internet on first run) so that
data/sample_images/ contains real exported Fashion-MNIST *test-split* images,
as the brief requires. This script only produces simple synthetic 28x28
grayscale shapes so classify_product_image() has real .png files to read
while developing/testing Part 3 offline.
"""
import os
import numpy as np
from PIL import Image

os.makedirs("data/sample_images", exist_ok=True)

CLASSES = ["T-shirt-top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle-boot"]

rng = np.random.default_rng(7)
for i, name in enumerate(CLASSES[:6]):
    arr = np.zeros((28, 28), dtype=np.uint8)
    # simple deterministic silhouette-ish placeholder per class index, plus noise
    if i % 2 == 0:
        arr[6:22, 8:20] = 180
    else:
        arr[4:24, 6:22] = 140
    arr = np.clip(arr.astype(int) + rng.integers(-10, 10, arr.shape), 0, 255).astype(np.uint8)
    fname = f"data/sample_images/{i:02d}_{name}_PLACEHOLDER.png"
    Image.fromarray(arr, mode="L").save(fname)
    print("wrote", fname)
