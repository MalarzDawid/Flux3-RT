# Flux3 - Benchmarks

FLUX.3 Image Klein image-to-image benchmarks on an NVIDIA RTX 3090 at 512 × 512 in BF16. The full pipeline runs 16 denoising steps with cached text embeddings and skips prompt upsampling.

| Component | Mean (ms) | P50 (ms) | P95 (ms) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| Text encoder | 31.653 | 31.650 | 31.733 | 8.365 |
| VAE encoder | 31.633 | 31.460 | 32.482 | 0.476 |
| VAE decoder | 59.060 | 59.198 | 59.481 | 0.758 |
| Transformer (1 forward pass) | 348.295 | 348.668 | 349.584 | 10.671 |
| Denoising (16 steps) | 5593.893 | 5589.324 | 5623.275 | 10.672 |
| **Full pipeline (PIL → PIL)** | **5687.362** | **5691.566** | **5708.281** | **11.260** |
