"""Convert an MLX checkpoint into a standard Hugging Face GPT-2 folder."""

import argparse

import mlx.core as mx
import numpy as np
import torch
from mlx.utils import tree_flatten
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

from model import CONTEXT, HEADS, VOCAB, WIDTH, load
from prepare_data import ASSISTANT, DATA, EOS, PAD, SPECIAL, USER

CHAT_TEMPLATE = (
    "{{- '<|user|>' + messages[0]['content'] -}}"
    "{%- if messages | length == 2 -%}{{- '<|assistant|>' + messages[1]['content'] + eos_token -}}"
    "{%- elif add_generation_prompt -%}{{- '<|assistant|>' -}}{%- endif -%}"
)
# Hugging Face name -> MLX name, inside each block.
NAMES = {"ln_1": "ln_1", "attn.c_attn": "qkv", "attn.c_proj": "attn_out",
         "ln_2": "ln_2", "mlp.c_fc": "fc", "mlp.c_proj": "mlp_out"}


def export(checkpoint, folder):
    source = load(checkpoint, mx.float32)
    weights = {key: torch.from_numpy(np.array(value)) for key, value in tree_flatten(source.parameters())}
    state = {
        "transformer.wte.weight": weights["token.weight"],
        "transformer.wpe.weight": weights["pos.weight"],
        "transformer.ln_f.weight": weights["norm.weight"],
        "transformer.ln_f.bias": weights["norm.bias"],
        "lm_head.weight": weights["token.weight"],
    }
    for i in range(len(source.blocks)):
        for hf, ours in NAMES.items():
            weight = weights[f"blocks.{i}.{ours}.weight"]
            # GPT-2's Conv1D layers store weights transposed.
            state[f"transformer.h.{i}.{hf}.weight"] = weight if hf.startswith("ln_") else weight.T.contiguous()
            state[f"transformer.h.{i}.{hf}.bias"] = weights[f"blocks.{i}.{ours}.bias"]

    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=VOCAB, n_positions=CONTEXT, n_embd=WIDTH, n_layer=len(source.blocks),
        n_head=HEADS, n_inner=4 * WIDTH, activation_function="gelu_new",
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        bos_token_id=EOS, eos_token_id=EOS, pad_token_id=PAD,
    )).eval()
    model.load_state_dict(state)
    model.generation_config.suppress_tokens = [PAD, USER, ASSISTANT]
    tokenizer = GPT2TokenizerFast(
        tokenizer_file=str(DATA / "tokenizer.json"), bos_token=SPECIAL[EOS], eos_token=SPECIAL[EOS],
        unk_token=SPECIAL[EOS], pad_token=SPECIAL[PAD], additional_special_tokens=SPECIAL[USER:],
        model_max_length=CONTEXT, clean_up_tokenization_spaces=False,
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)

    # Both frameworks must agree before we trust the export.
    ids = tokenizer("Hello, how are you? مرحبًا", return_tensors="pt").input_ids
    with torch.inference_mode():
        actual = model(ids).logits.numpy()
    np.testing.assert_allclose(actual, np.array(source(mx.array(ids.numpy()))), rtol=2e-4, atol=6e-4)
    print(f"Saved {folder}: {sum(p.numel() for p in model.parameters()):,} parameters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="e.g. runs/focus.safetensors")
    parser.add_argument("folder", help="e.g. models/gpt2-100m-chat-refined")
    args = parser.parse_args()
    export(args.checkpoint, args.folder)
