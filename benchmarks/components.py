import torch
from diffusers import ModularPipeline

from flux3_rt.timing import measure, summarize

MODEL_ID = "black-forest-labs/flux-3-image-klein"
PROMPT = "A detailed graphite pencil drawing of the original scene"


def load_text_encoder():
    blocks = ModularPipeline.from_pretrained(MODEL_ID).blocks
    text_block = blocks.sub_blocks.pop("text_encoder")

    text_pipe = text_block.init_pipeline(MODEL_ID)
    text_pipe.load_components(dtype=torch.bfloat16)
    text_pipe.to("cuda")
    return text_pipe


if __name__ == "__main__":
    text_pipe = load_text_encoder()
    torch.cuda.reset_peak_memory_stats()

    # measure text_pipe(prompt=PROMPT) and print the summary
    print(summarize(measure(lambda: text_pipe(prompt=PROMPT))))

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    print(f"Peak memory: {peak_gb:.2f} GiB")