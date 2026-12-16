"""Train the model one stage at a time: python train.py <stage>."""

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from tokenizers import Tokenizer

from model import CONTEXT, NEW_BLOCKS, Decoder, grow, load, save
from prepare_data import ASSISTANT, DATA, EOS, PAD, SEED, USER

RUNS = Path(__file__).parent / "runs"
LANGUAGES = ("ar", "en")
TOKENS_PER_STEP = 8 * CONTEXT

# Next-token pretraining: target tokens and peak learning rate.
PRETRAIN = {"pretrain": (480_000_000, 4e-4), "grow": (1_048_576, 1.5e-4)}
# Supervised stages: (start from, peak learning rate, epochs, trainable final blocks).
SFT = {
    "sft": ("grow", 1.5e-4, 2, None),
    "chat": ("sft", 7e-5, 3, None),
    "refine": ("chat", 8e-5, 3, None),
    "focus": ("refine", 1.2e-4, 3, 6),
}


def loss_fn(model, inputs, targets, mask):
    losses = nn.losses.cross_entropy(model(inputs).astype(mx.float32), targets, reduction="none")
    return mx.sum(losses * mask) / mx.sum(mask)


def learning_rate(step, total, peak):
    """Linear warmup for 3% of training, then cosine decay to 10% of the peak."""
    warmup = max(1, int(total * 0.03))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def make_step(model, optimizer):
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    def step(inputs, targets, mask, rate):
        optimizer.learning_rate = rate
        loss, gradients = loss_and_grad(model, inputs, targets, mask)
        gradients, _ = optim.clip_grad_norm(gradients, max_norm=1.0)
        optimizer.update(model, gradients)
        return loss

    return mx.compile(step, inputs=state, outputs=state)


def evaluate(model, batches):
    """Mean loss over the two languages, from (language, batch) pairs."""
    totals = {lang: [0.0, 0] for lang in LANGUAGES}
    for lang, batch in batches:
        tokens = int(mx.sum(batch[2]).item())
        totals[lang][0] += loss_fn(model, *batch).item() * tokens
        totals[lang][1] += tokens
    return sum(loss / tokens for loss, tokens in totals.values()) / len(totals)


# ---------------------------------------------------------------- pretraining

def read_blocks(path, limit=None):
    """Cut a token file into windows of 1,025: inputs plus shifted targets."""
    ids = np.fromfile(path, dtype="<u2", count=limit or -1)
    return ids[:len(ids) // (CONTEXT + 1) * (CONTEXT + 1)].reshape(-1, CONTEXT + 1)


def causal_batch(blocks, length):
    x = blocks[:, :-1].reshape(-1, length).astype(np.int32)
    y = blocks[:, 1:].reshape(-1, length).astype(np.int32)
    return mx.array(x), mx.array(y), mx.ones(x.shape, dtype=mx.bool_)


def pretraining_data(stage):
    tokens = DATA / "tokens"
    data = {}
    for lang in LANGUAGES:
        if stage == "pretrain":
            wiki = read_blocks(tokens / f"wiki-{lang}.train.u16")
            stories = read_blocks(tokens / f"stories-{lang}.train.u16")
        else:  # unseen Wikipedia plus a little story replay
            wiki = read_blocks(tokens / f"wiki-{lang}.grow.u16")
            stories = read_blocks(tokens / f"stories-{lang}.train.u16", limit=10_000_000)
        blocks = np.concatenate([wiki, stories])
        data[lang] = blocks[:len(blocks) // 4 * 4]
    return data


def pretrain(stage):
    total_tokens, peak = PRETRAIN[stage]
    total = math.ceil(total_tokens / TOKENS_PER_STEP)
    if stage == "pretrain":
        model = Decoder(23)
    else:
        model = grow(load(RUNS / "pretrain.safetensors"))
        model.freeze()  # only the new blocks learn
        for index in NEW_BLOCKS:
            model.blocks[index].unfreeze()
    optimizer = optim.AdamW(peak, betas=(0.9, 0.95), weight_decay=0.1)
    optimizer.init(model.trainable_parameters())

    start = 0
    resume = RUNS / f"{stage}-resume.safetensors"
    if resume.exists():
        saved, metadata = mx.load(str(resume), return_metadata=True)
        model.load_weights([(k[6:], v) for k, v in saved.items() if k.startswith("model.")])
        optimizer.state = tree_unflatten([(k[6:], v) for k, v in saved.items() if k.startswith("optim.")])
        start = int(metadata["step"])

    step_fn = make_step(model, optimizer)
    data = pretraining_data(stage)
    validation = []
    for lang in LANGUAGES:
        for source in ("wiki", "stories"):
            blocks = read_blocks(DATA / "tokens" / f"{source}-{lang}.validation.u16")[:24]
            validation += [(lang, causal_batch(blocks[i:i + 4], CONTEXT)) for i in range(0, len(blocks), 4)]

    order = {}
    for index in range(start, total):
        selected = []
        for offset, lang in enumerate(LANGUAGES):
            epoch, position = divmod(index * 4, len(data[lang]))
            if order.get(lang, (None,))[0] != epoch:
                rng = np.random.default_rng(SEED + 2 * epoch + offset)
                order[lang] = (epoch, rng.permutation(len(data[lang])))
            selected.append(data[lang][order[lang][1][position:position + 4]])
        # Mostly short windows for speed; every tenth step uses the full context.
        batch = causal_batch(np.concatenate(selected), CONTEXT if index % 10 == 9 else 256)
        loss = step_fn(*batch, mx.array(learning_rate(index, total, peak)))
        mx.eval(loss, model.state, optimizer.state)
        step = index + 1
        if step % 100 == 0:
            print(f"step {step}/{total}  loss {loss.item():.3f}", flush=True)
        if step % 500 == 0 or step == total:
            print(f"step {step}  validation loss {evaluate(model, validation):.3f}", flush=True)
            state = {f"model.{k}": v for k, v in tree_flatten(model.parameters())}
            state.update({f"optim.{k}": v for k, v in tree_flatten(optimizer.state)})
            mx.save_safetensors(str(resume), state, metadata={"step": str(step)})
    save(RUNS / f"{stage}.safetensors", model)


# ------------------------------------------------------ supervised fine-tuning

def encode_example(tokenizer, prompt, answer, buckets):
    """<|user|> prompt <|assistant|> answer <|endoftext|>, scored on the answer only."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    answer_ids = tokenizer.encode(answer, add_special_tokens=False).ids
    ids = [USER] + prompt_ids + [ASSISTANT] + answer_ids + [EOS]
    length = next(size for size in buckets if len(ids) <= size)
    inputs = np.full(length, PAD, dtype=np.int32)
    targets = inputs.copy()
    inputs[:len(ids) - 1] = ids[:-1]
    targets[:len(ids) - 1] = ids[1:]
    mask = np.zeros(length, dtype=bool)
    mask[len(prompt_ids) + 1:len(ids) - 1] = True
    return inputs, targets, mask


class Examples:
    """Instruction pairs grouped by language and padded length."""

    def __init__(self, path, tokenizer, buckets=(32, 64, 96, 192, 384)):
        groups = {}
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            example = encode_example(tokenizer, row["prompt"], row["answer"], buckets)
            groups.setdefault((row["lang"], len(example[0])), []).append(example)
        self.groups = {key: [np.stack(part) for part in zip(*rows)] for key, rows in groups.items()}

    def batches(self, epoch=None, size=24):
        """Yield (language, batch). Pass an epoch number to shuffle."""
        rng = np.random.default_rng(SEED + (epoch or 0))
        order = []
        for key, (inputs, _, _) in self.groups.items():
            indices = np.arange(len(inputs)) if epoch is None else rng.permutation(len(inputs))
            order += [(key, indices[i:i + size]) for i in range(0, len(inputs), size)]
        if epoch is not None:
            rng.shuffle(order)
        for key, indices in order:
            yield key[0], tuple(mx.array(part[indices]) for part in self.groups[key])


def finetune(stage):
    source, peak, epochs, last_blocks = SFT[stage]
    model = load(RUNS / f"{source}.safetensors")
    if last_blocks:
        model.freeze()
        for block in model.blocks[-last_blocks:]:
            block.unfreeze()
    tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    train = Examples(DATA / stage / "train.jsonl", tokenizer)
    validation = Examples(DATA / stage / "validation.jsonl", tokenizer)

    optimizer = optim.AdamW(peak, betas=(0.9, 0.95), weight_decay=0.01)
    optimizer.init(model.trainable_parameters())
    step_fn = make_step(model, optimizer)
    total = epochs * sum(1 for _ in train.batches())
    step, best = 0, math.inf
    for epoch in range(epochs):
        for _, batch in train.batches(epoch):
            loss = step_fn(*batch, mx.array(learning_rate(step, total, peak)))
            mx.eval(loss, model.state, optimizer.state)
            step += 1
        score = evaluate(model, validation.batches())
        print(f"{stage}: epoch {epoch + 1}/{epochs}  validation loss {score:.3f}", flush=True)
        if score < best:  # keep the best epoch
            best = score
            save(RUNS / f"{stage}.safetensors", model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*PRETRAIN, *SFT])
    stage = parser.parse_args().stage
    RUNS.mkdir(exist_ok=True)
    mx.random.seed(SEED)
    (pretrain if stage in PRETRAIN else finetune)(stage)


if __name__ == "__main__":
    main()
