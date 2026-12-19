"""Fine-tune only NanoMind weights on local question and answer pairs."""
import argparse
import hashlib
import json
from pathlib import Path

import tensorflow as tf

from .dataset import MODEL
from .finetune import BASE
from .generate import load
from .tokenizer import Tokenizer
from .train import train

FACTS = Path("qa/facts.jsonl")
OUTPUT = Path("checkpoints/qa")


def prompt(question):
    return "<user>" + " ".join(question.lower().split()).rstrip("?.!") + "<assistant>"


def encode(tok, question, answer):
    prefix = tok.encode(prompt(question), bos=True)
    target = tok.encode(answer, eos=True)
    ids = prefix + target
    if len(ids) > 257:
        raise ValueError(f"Pair exceeds context: {question}")
    return ids[:-1], ids[1:], [0.] * (len(prefix) - 1) + [1.] * len(target)


def facts(path=FACTS):
    seen = set()
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        questions, answer = row["questions"], row["answer"]
        if not isinstance(questions, list) or len(questions) < 2 or not answer.strip():
            raise ValueError("Provide training and validation questions and one answer")
        for question in questions:
            if not question.strip() or prompt(question) in seen:
                raise ValueError(f"Empty or duplicate question: {question}")
            seen.add(prompt(question))
        yield questions, answer


def prepare(path):
    tok = Tokenizer()
    splits = {"train": [], "validation": []}
    for questions, answer in facts(path):
        for i, question in enumerate(questions):
            split = "validation" if i == len(questions)-1 else "train"
            splits[split].append(encode(tok, question, answer))
    if not splits["train"]:
        raise ValueError("Empty Q&A corpus")
    width = max(len(row[0]) for rows in splits.values() for row in rows)
    tensors = {}
    for split, rows in splits.items():
        tensors[split] = tuple(tf.constant([v + [0]*(width-len(v)) for v in values], dtype)
                               for values, dtype in zip(zip(*rows), (tf.int32, tf.int32, tf.float32)))
        print(split, len(rows), "pairs", flush=True)

    def batches(split, batch_size, seed=42):
        ds = tf.data.Dataset.from_tensor_slices(tensors[split])
        if split == "train":
            ds = ds.shuffle(len(splits[split]), seed=seed)
        return ds.batch(batch_size).prefetch(1)
    return batches


def run(args):
    batches = prepare(args.data)
    model = None
    if args.resume:
        source = json.loads((args.output / "manifest.json").read_text())["source"]
    else:
        source = tf.train.latest_checkpoint(str(args.base))
        model, _ = load(args.base, MODEL, source)
    info = dict(task="qa-v1", source=source, model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest())
    train(args.output, args.epochs, 12, args.resume, batches_for=batches, initial_model=model,
          manifest=json.dumps(info, sort_keys=True).encode(), learning_rate=0.00065)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=FACTS)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("epochs must be positive")
    run(args)
