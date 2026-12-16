"""Single-turn chat with an exported model, in Arabic or English."""

import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="model folder, e.g. models/gpt2-100m-chat-refined")
    parser.add_argument("prompt", nargs="?", help="omit to chat interactively")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()

    def reply(prompt):
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, return_tensors="pt", return_dict=True,
        )
        output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        print(tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip())

    if args.prompt:
        reply(args.prompt)
        return
    while True:
        try:
            prompt = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt:
            reply(prompt)


if __name__ == "__main__":
    main()
