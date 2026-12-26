import argparse
import torch
from PIL import Image

from diffusers import ModularPipeline

from flux3_rt.timing import measure, summarize, warmup

MODEL_ID = "black-forest-labs/flux-3-image-klein"
PROMPT = "A detailed graphite pencil drawing of the original scene"

@torch.inference_mode()
def report(name, fn):
    warmup(fn)

    torch.cuda.reset_peak_memory_stats()

    baseline = torch.cuda.memory_allocated() / 1024**3
    stats = summarize(measure(fn))
    peak = torch.cuda.max_memory_allocated() / 1024**3

    print(f"\n{name}")
    print("-" * 40)

    for key, value in stats.items():
        print(f"{key:>10}: {value:.3f} ms")

    print(f"  Baseline: {baseline:.3f} GiB")
    print(f"      Peak: {peak:.3f} GiB")
    print(f"     Extra: {peak - baseline:.3f} GiB")
    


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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("component", choices=["text", "vae", "decode"])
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
