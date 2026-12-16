# GPT-2 Bilingual 100M

A 100,346,368-parameter GPT-2-style language model for **Arabic and English**, pretrained, fine-tuned and aligned for single-turn chat on one Apple M1 Max laptop.

This is an educational project. The model holds short exchanges, but it often makes mistakes and has had no safety training. Do not rely on its answers.

## Chat with a trained model

This repository holds the code only; the trained weights are not included. After running the pipeline below:

```bash
python chat.py models/gpt2-100m-chat-refined "hi"
```

Leave out the prompt to chat interactively. Each message is answered on its own; the model keeps no conversation history. `gpt2-100m-base` only continues text, so chat with one of the other three.

## Architecture

| | |
| --- | --- |
| Blocks | 31 (pre-norm, causal self-attention + GELU MLP) |
| Width / heads | 512 / 8 |
| Context | 1,024 tokens, learned positions |
| Vocabulary | 4,096, byte-level BPE shared by both languages |
| Output layer | Tied to the token embeddings |

## How it was trained

| Stage | `train.py` argument | What happens |
| --- | --- | --- |
| 1. Pretraining | `pretrain` | A 75M model (23 blocks) learns next-token prediction from random weights on about 480M tokens of Wikipedia and TinyStories. |
| 2. Growing to 100M | `grow` | Eight identity blocks are inserted, so the output starts unchanged. Only the new blocks train, on about 1M unseen tokens. |
| 3. Supervised fine-tuning | `sft` | All weights train on 2,800 instruction pairs. |
| 4a. Alignment: chat | `chat` | 4,683 short English and Egyptian Arabic conversations, with earlier instructions replayed. |
| 4b. Alignment: refinement | `refine` | 7,528 reading, instruction, arithmetic, translation and dialogue examples. |
| 4c. Alignment: focused pass | `focus` | 700 everyday requests, updating only the last 6 blocks. |

"Alignment" here means **supervised** alignment to a chat format. There is no preference data, reward model, DPO or RLHF. In every supervised stage the loss covers only the answer, and the epoch with the lowest validation loss is kept.

## Reproduce it

Training needs an Apple silicon Mac. The original 75M pretraining run took most of a day on an M1 Max.

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Pretraining text downloads automatically. The examples for the supervised stages are **not** in this repository, so add them first as described under [Data](#data).

```bash
./run.sh
```

`run.sh` downloads the pretraining text, trains the tokenizer, runs every stage and exports the four models. Pretraining saves its progress every 500 steps, so rerunning a stage continues where it stopped.

The results below come from models trained with a longer version of these scripts with extra run management. This is the cleaned-up version of the same pipeline, so a fresh run will be close but not bit-for-bit identical.

## Files

| File | Purpose |
| --- | --- |
| `model.py` | The decoder, and growing it from 23 to 31 blocks |
| `prepare_data.py` | Downloads text, trains the tokenizer, writes token files |
| `train.py` | All training stages |
| `export.py` | Converts a checkpoint to Hugging Face GPT-2 |
| `chat.py` | Chat with an exported model |
| `run.sh` | Runs the whole pipeline |

## Results

Perplexity on held-out test data (lower is better). "Answers" means only the reply part of held-out instructions.

| Model | Documents AR | Documents EN | Answers AR | Answers EN |
| --- | ---: | ---: | ---: | ---: |
| 75M pretrained | 8.62 | 7.00 | 20.88 | 12.92 |
| 100M pretrained | 8.55 | 6.95 | 20.72 | 12.84 |
| 100M after SFT | 13.27 | 10.11 | 12.66 | 9.07 |
| 100M after chat alignment | 14.95 | 11.02 | 11.97 | 8.97 |

Exact-match answers on two small test sets:

| Model | 48 everyday prompts | 14 reading checks |
| --- | ---: | ---: |
| 100M after SFT | 5 | 9 |
| 100M after chat alignment | 5 | 10 |
| 100M final (refined) | 10 | 8 |

How to read these:

- The final model is better on everyday prompts and **worse** on the earlier reading checks.
- Both sets are tiny and written for this project. The 48 prompts were also used to choose between refinement variants, so treat them as development data.
- Growing from 75M to 100M gained under 1%. The new blocks saw very little data.
- A simple baseline that copies the answer of the most similar training question scores 11 of 14 on the reading checks, so those checks are weak evidence of reading ability.

## Data

No training data is included in this repository. Each dataset is linked below, with the sample taken from it.

### Pretraining text

`prepare_data.py` downloads these at pinned commits. Only one file (shard) of each is used.

| Dataset | File used | Tokens kept | Licence |
| --- | --- | ---: | --- |
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), Arabic | `20231101.ar`, shard 1 of 7 | 117M | CC BY-SA 3.0 and GFDL |
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), English | `20231101.en`, shard 1 of 41 | 117M | CC BY-SA 3.0 and GFDL |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | `data`, shard 1 of 4 | 78M | CDLA-Sharing-1.0 |
| [Multilingual TinyStories](https://huggingface.co/datasets/Gabrui/multilingual_TinyStories), Arabic | `arabic`, shard 1 of 5 | 76M | See the dataset card |

The `grow` stage draws on 40M further Wikipedia tokens per language, not seen in pretraining, mixed with 10M story tokens per language. It trains on only about 1M tokens from that pool.

### Supervised examples

| Dataset | What was taken | Licence |
| --- | --- | --- |
| [Alpaca Arabic GPT-4](https://huggingface.co/datasets/FreedomIntelligence/Alpaca-Arabic-GPT4) | Arabic single-turn instruction and reply pairs | Apache-2.0 |
| [Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | English instructions, with their context, and responses | CC BY-SA 3.0 |
| [Aya Dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | English and Standard Arabic pairs, original annotations preferred | Apache-2.0 |

Pairs were filtered by language and length (at most 384 tokens) and deduplicated by prompt. The number of training examples from each source, per stage, with both languages together:

| Stage | Alpaca | Dolly | Aya | Written for this project | Total | Validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sft` | 650 | 650 | 780 | 720 | 2,800 | 320 |
| `chat` | 924 | 893 | 0 | 2,866 | 4,683 | 160 |
| `refine` | 943 | 924 | 900 | 4,761 | 7,528 | 212 |
| `focus` | 15 | 9 | 8 | 668 | 700 | 100 |

### Adding your own examples

Each supervised stage reads `data/<stage>/train.jsonl` and `data/<stage>/validation.jsonl`, one JSON object per line. `lang` is `ar` or `en`, and each file needs both languages in validation:

```json
{"lang": "en", "prompt": "My bus just left without me.", "answer": "That's frustrating. Check when the next one comes."}
{"lang": "ar", "prompt": "خلصت التقرير أخيرا", "answer": "برافو عليك! خد استراحة صغيرة دلوقتي."}
```
