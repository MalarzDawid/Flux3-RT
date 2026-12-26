import argparse
import gc
import torch
from PIL import Image

from diffusers import ModularPipeline

from flux3_rt.timing import measure, summarize, warmup

MODEL_ID = "black-forest-labs/flux-3-image-klein"
PROMPT = "A detailed graphite pencil drawing of the original scene"

@torch.inference_mode()
def report(name, fn, warmup_iterations=10, iterations=100):
    warmup(fn, iterations=warmup_iterations)

    torch.cuda.reset_peak_memory_stats()

    baseline = torch.cuda.memory_allocated() / 1024**3
    stats = summarize(measure(fn, iterations=iterations))
    peak = torch.cuda.max_memory_allocated() / 1024**3

    print(f"\n{name}")
    print("-" * 40)

    for key, value in stats.items():
        print(f"{key:>10}: {value:.3f} ms")

    print(f"  Baseline: {baseline:.3f} GiB")
    print(f"      Peak: {peak:.3f} GiB")
    print(f"     Extra: {peak - baseline:.3f} GiB")
    
@torch.inference_mode()
def prepare_conditioning():
    text_pipe = load_text_encoder()

    prompt_embeds = text_pipe(prompt=PROMPT, output="prompt_embeds")

    del text_pipe
    gc.collect()
    torch.cuda.empty_cache()

    vae_pipe = load_vae_encoder()

    image = Image.new("RGB", (512, 512), "gray")

    image_cond_latents = vae_pipe(
        image=image,
        output="image_cond_latents"
    )

    del vae_pipe
    gc.collect()
    torch.cuda.empty_cache()

    return prompt_embeds, image_cond_latents

@torch.inference_mode()
def capture_transformer_inputs(
    denoise_pipe,
    prompt_embeds,
    image_cond_latents,
):
    captured = {}

    def capture_hook(module, args, kwargs):
        if captured:
            return

        for name, value in kwargs.items():
            if isinstance(value, torch.Tensor):
                captured[name] = value.clone()
            else:
                captured[name] = value

    handle = denoise_pipe.transformer.register_forward_pre_hook(
        capture_hook,
        with_kwargs=True,
    )

    try:
        denoise_pipe(
            prompt_embeds=prompt_embeds,
            image_cond_latents=image_cond_latents,
            height=512,
            width=512,
            num_inference_steps=16,
        )
    finally:
        handle.remove()

    return captured

def load_text_encoder():
    blocks = ModularPipeline.from_pretrained(MODEL_ID).blocks
    text_block = blocks.sub_blocks.pop("text_encoder")

    text_pipe = text_block.init_pipeline(MODEL_ID)
    text_pipe.load_components(dtype=torch.bfloat16)
    text_pipe.to("cuda")
    return text_pipe

def load_vae_encoder():
    blocks = ModularPipeline.from_pretrained(MODEL_ID).blocks
    vae_block = blocks.sub_blocks["vae_encoder"].sub_blocks["image_conditioning"]

    vae_pipe = vae_block.init_pipeline(MODEL_ID)
    vae_pipe.load_components(dtype=torch.bfloat16)
    vae_pipe.to("cuda")
    return vae_pipe

def load_vae_decoder():
    blocks = ModularPipeline.from_pretrained(MODEL_ID).blocks
    decode_block = blocks.sub_blocks["decode"]

    decode_pipe = decode_block.init_pipeline(MODEL_ID)
    decode_pipe.load_components(dtype=torch.bfloat16)
    decode_pipe.to("cuda")
    return decode_pipe

def load_denoise():
    blocks = ModularPipeline.from_pretrained(MODEL_ID).blocks
    denoise_block = blocks.sub_blocks["denoise"].sub_blocks["image_conditioned"]

    denoise_pipe = denoise_block.init_pipeline(MODEL_ID)
    denoise_pipe.load_components(dtype=torch.bfloat16)
    denoise_pipe.to("cuda")
    
    return denoise_pipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("component", choices=["text", "vae", "decode", "conditioning", "transformer", "denoise"])
    args = parser.parse_args()

    if args.component == "text":
        text_pipe = load_text_encoder()
        report("text_encoder", lambda: text_pipe(prompt=PROMPT))
    elif args.component == "vae":
        vae_pipe = load_vae_encoder()
        image = Image.new("RGB", (512, 512), "gray")
        state = vae_pipe(image=image)
        report("vae_encoder", lambda: vae_pipe(image=image))
    elif args.component == "decode":
        decode_pipe = load_vae_decoder()

        latents = torch.randn(
            (1, 128, 32, 32),
            device="cuda",
            dtype=torch.bfloat16,
        )

        report("vae_decoder", lambda: decode_pipe(latents=latents))
    elif args.component == "conditioning":
        prompt_embeds, image_cond_latents = prepare_conditioning()

        print("Prompt embeddings:")
        print(prompt_embeds.shape)
        print(prompt_embeds.dtype)
        print(prompt_embeds.device)

        print("\nImage conditioning latents:")

        for latent in image_cond_latents:
            print(latent.shape)
            print(latent.dtype)
            print(latent.device)
        
        memory = torch.cuda.memory_allocated() / 1024**3

        print(f"\nAllocated VRAM: {memory:.4f} GiB")

    elif args.component == "transformer":
        prompt_embeds, image_cond_latents = prepare_conditioning()

        denoise_pipe = load_denoise()

        inputs = capture_transformer_inputs(
            denoise_pipe,
            prompt_embeds,
            image_cond_latents,
        )

        transformer = denoise_pipe.transformer

        report("transformer", lambda: transformer(**inputs))

    elif args.component == "denoise":
        prompt_embeds, image_cond_latents = prepare_conditioning()

        denoise_pipe = load_denoise()

        def run_denoise():
            return denoise_pipe(
                prompt_embeds=prompt_embeds,
                image_cond_latents=image_cond_latents,
                height=512,
                width=512,
                num_inference_steps=16,
            )

        report("denoise_16_steps", run_denoise, warmup_iterations=2, iterations=10)
