import argparse
import gc
import platform
from contextlib import nullcontext
from functools import partial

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
    report,
)
from flux3_rt.timing import warmup

STEPS = 16
TARGET_MODULES = {
    "Flux3Transformer2DModel",
    "Flux3ModeTransformerBlock",
    "Flux3SingleTransformerBlock",
    "Flux3Attention",
    "Flux3FeedForward",
}


def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return count


def pre_hook(module, args, *, name):
    torch.cuda.nvtx.range_push(name)


def post_hook(module, args, output):
    torch.cuda.nvtx.range_pop()


@torch.inference_mode()
def benchmark(size, warmup_iterations, iterations):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"Python: {platform.python_version()}, PyTorch: {torch.__version__}, "
        f"CUDA: {torch.version.cuda}, Diffusers: {diffusers.__version__}"
    )
    print(f"Model: {MODEL_ID}, size: {size}x{size}, steps: {STEPS}")
    print(f"Warmup: {warmup_iterations}, iterations: {iterations}")
    torch.manual_seed(42)
    image = Image.new("RGB", (size, size), "gray")

    text = load_text_encoder()
    embeds = text(prompt=PROMPT, output="prompt_embeds")
    del text
    gc.collect()
    torch.cuda.empty_cache()

    encode = load_vae_encoder()
    denoise = load_denoise()
    decode = load_vae_decoder()

    def frame(mark=nullcontext):
        with mark("Frame"):
            with mark("Vae Encode"):
                reference = encode(image=image, output="image_cond_latents")
            with mark("Denoise"):
                latents = denoise(
                    prompt_embeds=embeds,
                    image_cond_latents=reference,
                    height=size,
                    width=size,
                    num_inference_steps=STEPS,
                    output="latents",
                )
            with mark("Vae Decode"):
                return decode(latents=latents, output_type="pil", output="images")[0]

    # Validate and warm up without our NVTX ranges or module hooks.
    sample = frame()
    if not isinstance(sample, Image.Image) or sample.size != image.size:
        raise RuntimeError(f"Expected one {size}x{size} PIL image")
    del sample
    warmup(frame, iterations=warmup_iterations)

    handles = []
    try:
        for path, module in denoise.transformer.named_modules():
            if type(module).__name__ not in TARGET_MODULES:
                continue

            # The root module has an empty path. Bind each child to its own path.
            start = partial(pre_hook, name=path or "Transformer")
            handles.append(module.register_forward_pre_hook(start))
            handles.append(module.register_forward_hook(post_hook, always_call=True))

        report(
            "pipeline_pil_to_pil",
            lambda: frame(torch.cuda.nvtx.range),
            warmup_iterations=0,
            iterations=iterations,
        )
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=positive, default=1024)
    parser.add_argument("--warmup", type=positive, default=2)
    parser.add_argument("--iterations", type=positive, default=10)
    args = parser.parse_args()
    benchmark(args.size, args.warmup, args.iterations)
