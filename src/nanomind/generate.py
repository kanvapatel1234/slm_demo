"""Continue a story from the latest saved NanoMind checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .model import NanoMind
from .tokenizer import PREFIX, Tokenizer


def load(directory, tokenizer_path, checkpoint=None):
    checkpoint = checkpoint or tf.train.latest_checkpoint(str(directory))
    if not checkpoint:
        raise FileNotFoundError(f"No checkpoint in {directory}")
    info = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != info["model_sha256"]:
        raise ValueError("Use the tokenizer saved for this training run")
    model = NanoMind()
    model(tf.zeros([1, 1], tf.int32))
    # Keras can store shared variables under optimizer paths in TF checkpoints.
    optimizer = tf.keras.optimizers.AdamW()
    optimizer.build(model.trainable_variables)
    state = tf.train.Checkpoint(model=model, optimizer=optimizer, epoch=tf.Variable(0))
    state.restore(checkpoint).assert_consumed()
    print(f"Loaded {checkpoint} (epoch {int(state.epoch.numpy())})")
    return model, Tokenizer(tokenizer_path)


def sample(scores, history, rng, temperature, top_k, top_p, penalty):
    scores = np.array(scores, dtype=np.float64, copy=True)
    seen = np.unique(history)
    scores[seen] = np.where(scores[seen] > 0, scores[seen] / penalty, scores[seen] * penalty)
    scores[[0, 1, 2, 4, 5, 6]] = -np.inf  # Only EOS may end a story.
    if temperature == 0:
        return int(scores.argmax())
    order = np.argsort(-scores)[:top_k or None]
    probs = np.exp((scores[order] - scores[order[0]]) / temperature)
    probs /= probs.sum()
    cutoff = np.searchsorted(probs.cumsum(), top_p) + 1
    probs = probs[:cutoff]
    return int(rng.choice(order[:cutoff], p=probs / probs.sum()))


def iter_tokens(model, tokenizer, prompt, *, max_new_tokens=64, temperature=0.8,
                top_k=40, top_p=0.9, penalty=1.1, seed=42):
    if (max_new_tokens < 1 or top_k < 0 or not 0 < top_p <= 1 or
            not 0 <= temperature < np.inf or not 1 <= penalty < np.inf):
        raise ValueError("Invalid generation settings")
    rng = np.random.default_rng(seed)
    ids = tokenizer.encode(prompt, bos=True)
    cache = None
    for _ in range(max_new_tokens):
        window = ids[-model.context:]
        if cache is not None and cache[0][0].shape[2] >= model.context:
            cache = None  # Recompute positions and states for the shifted window.
        tokens = window if cache is None else window[-1:]
        logits, cache = model.next_logits(tf.constant([tokens], tf.int32), cache)
        token = sample(logits[0].numpy(), window, rng, temperature, top_k, top_p, penalty)
        if token == tokenizer.special_ids["<eos>"]:
            break
        ids.append(token)
        yield token


def generate(model, tokenizer, prompt, *, return_new_ids=False, **options):
    new = list(iter_tokens(model, tokenizer, prompt, **options))
    return new if return_new_ids else tokenizer.decode(tokenizer.encode(prompt, bos=True) + new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/tinystories-pilot"))
    parser.add_argument("--tokenizer", type=Path, default=PREFIX.with_suffix(".model"))
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=42)
    options = vars(parser.parse_args())
    model, tokenizer = load(options.pop("checkpoint_dir"), options.pop("tokenizer"))
    print(generate(model, tokenizer, **options))
