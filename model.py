"""A GPT-2 decoder in MLX, and the step that grows it from 23 to 31 blocks."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

VOCAB, CONTEXT, WIDTH, HEADS = 4096, 1024, 512, 8
# Positions of the eight blocks added when the 75M model (23 blocks) grows to 100M (31).
NEW_BLOCKS = (3, 7, 11, 15, 19, 23, 27, 30)


class Linear(nn.Linear):
    """Stores float32 weights but computes in the input's precision."""

    def __init__(self, inputs, outputs, std=0.02):
        super().__init__(inputs, outputs)
        self.weight = mx.random.normal((outputs, inputs)) * std
        self.bias = mx.zeros((outputs,))

    def __call__(self, x):
        return mx.addmm(self.bias.astype(x.dtype), x, self.weight.astype(x.dtype).T)


class LayerNorm(nn.LayerNorm):
    def __call__(self, x):
        return mx.fast.layer_norm(x, self.weight.astype(x.dtype), self.bias.astype(x.dtype), self.eps)


class Block(nn.Module):
    def __init__(self, layers):
        super().__init__()
        residual_std = 0.02 / (2 * layers) ** 0.5
        self.ln_1 = LayerNorm(WIDTH)
        self.qkv = Linear(WIDTH, 3 * WIDTH)
        self.attn_out = Linear(WIDTH, WIDTH, residual_std)
        self.ln_2 = LayerNorm(WIDTH)
        self.fc = Linear(WIDTH, 4 * WIDTH)
        self.mlp_out = Linear(4 * WIDTH, WIDTH, residual_std)

    def __call__(self, x):
        batch, length, _ = x.shape
        q, k, v = (
            t.reshape(batch, length, HEADS, WIDTH // HEADS).transpose(0, 2, 1, 3)
            for t in mx.split(self.qkv(self.ln_1(x)), 3, axis=-1)
        )
        attended = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=(WIDTH // HEADS) ** -0.5, mask="causal"
        )
        x = x + self.attn_out(attended.transpose(0, 2, 1, 3).reshape(batch, length, WIDTH))
        return x + self.mlp_out(nn.gelu_approx(self.fc(self.ln_2(x))))


class Decoder(nn.Module):
    """Learned positions, pre-norm blocks and tied input/output embeddings."""

    def __init__(self, layers, dtype=mx.bfloat16):
        super().__init__()
        self.dtype = dtype
        self.token = nn.Embedding(VOCAB, WIDTH)
        self.pos = nn.Embedding(CONTEXT, WIDTH)
        self.token.weight = mx.random.normal((VOCAB, WIDTH)) * 0.02
        self.pos.weight = mx.random.normal((CONTEXT, WIDTH)) * 0.02
        self.blocks = [Block(layers) for _ in range(layers)]
        self.norm = LayerNorm(WIDTH)

    def __call__(self, ids):
        x = (self.token(ids) + self.pos(mx.arange(ids.shape[1]))).astype(self.dtype)
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.token.weight.astype(self.dtype).T


def grow(model):
    """Insert blocks that start as an identity, so the output does not change."""
    blocks = list(model.blocks)
    layers = len(blocks) + len(NEW_BLOCKS)
    for index in NEW_BLOCKS:
        block = Block(layers)
        block.load_weights(tree_flatten(blocks[index - 1].parameters()))
        for output in (block.attn_out, block.mlp_out):
            output.weight = mx.zeros_like(output.weight)
            output.bias = mx.zeros_like(output.bias)
        blocks.insert(index, block)
    model.blocks = blocks
    return model


def save(path, model):
    mx.save_safetensors(str(path), dict(tree_flatten(model.parameters())))


def load(path, dtype=mx.bfloat16):
    weights = mx.load(str(path))
    layers = len({key.split(".")[1] for key in weights if key.startswith("blocks.")})
    model = Decoder(layers, dtype)
    model.load_weights(list(weights.items()))
    return model
