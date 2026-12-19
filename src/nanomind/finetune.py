"""Supervised next-sentence fine-tuning on TinyStories."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import tensorflow as tf

from .dataset import MODEL
from .generate import generate, load
from .tokenizer import Tokenizer, stories
from .train import train

DEFAULT = Path("checkpoints/story-sft")
BASE = Path("checkpoints/tinystories-pilot")


def prompt(opening):
    return f"<user>Write the next sentence: {opening.strip()}<assistant>"


def example(tokenizer, text):
    parts = re.split(r'(?<=[.!?])\s+', text, maxsplit=2)
    if len(parts) < 2 or parts[1][-1] not in ".!?":
        return None
    prefix = tokenizer.encode(prompt(parts[0]), bos=True)
    answer = tokenizer.encode(parts[1], eos=True)
    tokens = prefix + answer
    if len(tokens) > 257:
        return None
    # The last prompt position predicts the first answer token.
    weights = [0.] * (len(prefix) - 1) + [1.] * len(answer)
    return tokens[:-1], tokens[1:], weights


def prepare():
    tokenizer = Tokenizer()
    info = dict(task="next-sentence-v1", model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest())
    splits = {}
    for split in ("train", "validation"):
        rows = []
        for text in stories(Path("data/processed") / f"{split}.jsonl"):
            row = example(tokenizer, text)
            if row is not None:
                rows.append(row)
        if not rows:
            raise ValueError(f"No usable sentence pairs in {split}")
        info[split] = dict(count=len(rows), sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest())
        splits[split] = rows
        print(split, len(rows), "sentence pairs")

    def batches(split, batch_size, seed=42):
        rows = splits[split]
        signature = tuple(tf.TensorSpec([None], dtype)
                          for dtype in (tf.int32, tf.int32, tf.float32))
        ds = tf.data.Dataset.from_generator(lambda: iter(rows), output_signature=signature)
        ds = ds.apply(tf.data.experimental.assert_cardinality(len(rows)))
        if split == "train":
            ds = ds.shuffle(len(rows), seed=seed)
        return ds.padded_batch(batch_size).prefetch(1)

    return info, batches


def run(output, base, epochs, resume):
    info, batches = prepare()
    initial = None
    if resume:
        info["source"] = json.loads((output / "manifest.json").read_text())["source"]
    else:
        if output.exists():
            raise FileExistsError("Choose a new --output or use --resume")
        checkpoint = tf.train.latest_checkpoint(str(base))
        initial, _ = load(base, MODEL, checkpoint)
        info["source"] = checkpoint
    train(output, epochs, 4, resume, batches_for=batches, initial_model=initial,
          manifest=json.dumps(info, sort_keys=True).encode(), learning_rate=0.00005)


def chat(output, opening):
    model, tokenizer = load(output, MODEL)
    while True:
        text = opening if opening is not None else input("Story opening (/quit to exit)> ")
        if text.strip() == "/quit":
            break
        ids = generate(model, tokenizer, prompt(text), max_new_tokens=48, return_new_ids=True)
        print(tokenizer.decode(ids))
        if opening is not None:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--epochs", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--chat", action="store_true")
    mode.add_argument("--opening")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.chat or args.opening is not None:
        chat(args.output, args.opening)
    else:
        run(args.output, args.base, args.epochs, args.resume)
