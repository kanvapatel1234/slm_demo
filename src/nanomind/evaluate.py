"""Compare retained checkpoints on validation and optionally test the winner."""
import argparse
import json
import math
import time
from pathlib import Path

import tensorflow as tf

from .dataset import MODEL, ROOT, dataset
from .generate import generate, load
from .train import loss_parts

PROMPTS = ("Once upon a time", "A little fox found a key", "Lily opened the door")


def score(model, batches):
    total = count = correct = 0
    for x, y, weights in batches:
        logits = model(x, training=False)
        loss, n = loss_parts(logits, y, weights)
        hits = tf.argmax(logits, axis=-1, output_type=y.dtype) == y
        correct += int(tf.reduce_sum(tf.cast(hits, tf.float32) * weights))
        total += float(loss)
        count += int(n)
    if not count:
        raise ValueError("No valid targets to evaluate")
    mean = total / count
    return dict(targets=count, loss=mean, perplexity=math.exp(mean), accuracy=correct/count)


def trigrams(ids):
    grams = list(zip(ids, ids[1:], ids[2:]))
    return len(grams) - len(set(grams)), len(grams)


def benchmark(model, tokenizer):
    generate(model, tokenizer, PROMPTS[0], max_new_tokens=2)
    samples = []
    seconds = 0
    repeated = possible = tokens = 0
    for prompt in PROMPTS:
        start = time.perf_counter()
        ids = generate(model, tokenizer, prompt, return_new_ids=True, seed=42,
                       max_new_tokens=48)
        seconds += time.perf_counter() - start
        duplicates, size = trigrams(ids)
        repeated += duplicates
        possible += size
        tokens += len(ids)
        samples.append(dict(prompt=prompt, continuation=tokenizer.decode(ids), tokens=len(ids)))
    return dict(tokens_per_second=tokens/seconds, seconds=seconds, samples=samples,
                repeated_trigram_fraction=repeated/possible if possible else None)


def evaluate(directory, test):
    manifest = (directory / "manifest.json").read_bytes()
    if manifest != (ROOT / "manifest.json").read_bytes():
        raise ValueError("The active tokenized dataset does not match this run's manifest")
    state = tf.train.get_checkpoint_state(str(directory))
    if not state or not state.all_model_checkpoint_paths:
        raise FileNotFoundError(f"No retained checkpoints in {directory}")
    history = directory / "metrics.jsonl"
    rows = [json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
    results = {}
    for path in state.all_model_checkpoint_paths:
        name = Path(path).name
        model, tokenizer = load(directory, MODEL, path)
        validation = score(model, dataset("validation", 4))
        print(name, validation, flush=True)
        result = dict(validation=validation, generation=benchmark(model, tokenizer))
        for row in rows:
            if name == f"ckpt-{row['epoch']}":
                result["epoch_train_loss"] = row["train_loss"]
                result["validation_minus_train"] = validation["loss"] - row["train_loss"]
        results[name] = result
        weight_bytes = sum(v.shape.num_elements() * tf.as_dtype(v.dtype).size
                           for v in model.weights)
    winner = min(results, key=lambda key: results[key]["validation"]["loss"])
    report = dict(checkpoints=results, selected=winner, weight_bytes=weight_bytes,
                  manifest=json.loads(manifest))
    if test:
        if name != winner:
            model, _ = load(directory, MODEL, str(directory / winner))
        report["test"] = score(model, dataset("test", 4))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/tinystories-pilot"))
    parser.add_argument("--test", action="store_true", help="Also score the winner on held-out test data")
    args = parser.parse_args()
    report = evaluate(args.checkpoint_dir, args.test)
    path = args.checkpoint_dir / ("evaluation-test.json" if args.test else "evaluation.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print("Selected", report["selected"], "Report", path)
