"""Download the pretraining text, train the BPE tokenizer and write token files."""

import hashlib
import random
import re
import unicodedata
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATA = Path(__file__).parent / "data"
SPECIAL = ["<|pad|>", "<|endoftext|>", "<|user|>", "<|assistant|>"]
PAD, EOS, USER, ASSISTANT = range(len(SPECIAL))
SEED = 20261124
TOKENS_PER_LANGUAGE = 195_000_000  # 60% Wikipedia, 40% TinyStories
GROW_TOKENS = 40_000_000           # unseen Wikipedia text for the 100M stage

# name: (dataset, pinned commit, file, text column)
SOURCES = {
    "wiki-ar": ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
                "20231101.ar/train-00000-of-00007.parquet", "text"),
    "stories-ar": ("Gabrui/multilingual_TinyStories", "7fb5f327b907318dd95877a366e288f1971b64c1",
                   "arabic/train-00000-of-00005.parquet", "story"),
    "wiki-en": ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
                "20231101.en/train-00000-of-00041.parquet", "text"),
    "stories-en": ("roneneldan/TinyStories", "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
                   "data/train-00000-of-00004-2d5a1467fff1081b.parquet", "text"),
}
ARABIC = re.compile(r"[ء-يٮ-ۓ]")
LATIN = re.compile(r"[a-zA-Z]")


def in_language(text, lang):
    ar, en = len(ARABIC.findall(text)), len(LATIN.findall(text))
    total = max(ar + en, 1)
    return ar >= 0.7 * total if lang == "ar" else en >= 0.85 * total


def documents(name):
    """Yield (split, text) for each clean, unique document of a source."""
    repo, revision, filename, column = SOURCES[name]
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                           local_dir=DATA / "raw" / name)
    file = pq.ParquetFile(path)
    groups = list(range(file.num_row_groups))
    random.Random(SEED).shuffle(groups)
    seen = set()
    for batch in file.iter_batches(batch_size=512, columns=[column], row_groups=groups):
        for text in batch.column(0).to_pylist():
            if not isinstance(text, str):
                continue
            text = unicodedata.normalize("NFC", text).strip()
            if name.startswith("wiki") and len(text) > 16_000:
                text = text[:16_000]
                end = text.rfind("\n")
                if end > 8_000:
                    text = text[:end]
            if len(text) < 120 or "<|" in text or not in_language(text[:1200], name[-2:]):
                continue
            normal = " ".join(unicodedata.normalize("NFKC", text).split()).casefold()
            key = hashlib.blake2b(normal.encode(), digest_size=16).digest()
            if key in seen:
                continue
            seen.add(key)
            # The hash decides the split: 2% validation, 2% test, 96% train.
            bucket = int.from_bytes(key[:4], "little") % 100
            yield "validation" if bucket < 2 else "test" if bucket < 4 else "train", text


def build_tokenizer():
    """A 4,096-token byte-level BPE shared by both languages."""
    def samples():
        for name in SOURCES:
            characters = 0
            for split, text in documents(name):
                if split == "train":
                    yield text
                    characters += len(text)
                    if characters >= 4_000_000:
                        break

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(samples(), trainers.BpeTrainer(
        vocab_size=4096, min_frequency=2, special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    ))
    return tokenizer


def write_tokens(name, tokenizer):
    """Write uint16 token files. Wikipedia text past the train cap goes to `grow`."""
    share = 0.6 if name.startswith("wiki") else 0.4
    caps = {"train": int(TOKENS_PER_LANGUAGE * share), "validation": 196_608}
    if name.startswith("wiki"):
        caps["grow"] = GROW_TOKENS
    counts = dict.fromkeys(caps, 0)
    files = {split: (DATA / "tokens" / f"{name}.{split}.u16").open("wb") for split in caps}
    stream = documents(name)
    while counts != caps and (chunk := list(islice(stream, 256))):
        chunk = [(split, text) for split, text in chunk if split in caps]
        encodings = tokenizer.encode_batch([text for _, text in chunk], add_special_tokens=False)
        for (split, _), encoding in zip(chunk, encodings):
            if split == "train" and counts["train"] == caps["train"] and "grow" in caps:
                split = "grow"
            room = caps[split] - counts[split]
            if room > 0:
                ids = encoding.ids[:room - 1] + [EOS]
                np.asarray(ids, dtype="<u2").tofile(files[split])
                counts[split] += len(ids)
    for file in files.values():
        file.close()
    print(name, counts, flush=True)


def main():
    (DATA / "tokens").mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer()
    tokenizer.save(str(DATA / "tokenizer.json"))
    for name in SOURCES:
        write_tokens(name, tokenizer)


if __name__ == "__main__":
    main()
