import argparse
import gc
import platform

import diffusers
import torch
from PIL import Image

from components import (
    MODEL_ID,
    PROMPT,
    load_denoise,
    load_text_encoder,
    load_vae_decoder,
    load_vae_encoder,
    report
)

SIZE = 512
STEPS = 16

def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return count


@torch.inference_mode()
def benchmark(warmup, iterations):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Python: {platform.python_version()}, PyTorch: {torch.__version__}, "
          f"CUDA: {torch.version.cuda}, Diffusers: {diffusers.__version__}")
    print(f"Model: {MODEL_ID}, size: {SIZE}x{SIZE}, steps: {STEPS}")
    print(f"Warmup: {warmup}, iterations: {iterations}")
    torch.manual_seed(42)
    image = Image.new("RGB", (SIZE, SIZE), "gray")

    text = load_text_encoder()
    embeds = text(prompt=PROMPT, output="prompt_embeds")
    del text
    gc.collect()
    torch.cuda.empty_cache()

    encode = load_vae_encoder()
    denoise = load_denoise()
    decode = load_vae_decoder()

    def frame():
        reference = encode(image=image, output="image_cond_latents")
        latents = denoise(
            prompt_embeds=embeds,
            image_cond_latents=reference,
            height=SIZE,
            width=SIZE,
            num_inference_steps=STEPS,
            output="latents",
        )
        return decode(latents=latents, output_type="pil", output="images")[0]

    sample = frame()
    if not isinstance(sample, Image.Image) or sample.size != image.size:
        raise RuntimeError("Expected one 512x512 PIL image")
    del sample
    report("pipeline_pil_to_pil", frame, warmup_iterations=warmup, iterations=iterations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=positive, default=2)
    parser.add_argument("--iterations", type=positive, default=10)
    args = parser.parse_args()
    benchmark(args.warmup, args.iterations)