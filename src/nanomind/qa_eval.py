"""Score greedy answers, including the last phrasing held out per fact."""
import argparse
import hashlib
import json
from pathlib import Path

import tensorflow as tf

from .dataset import MODEL
from .generate import load
from .qa import FACTS, OUTPUT, facts, prompt


def predict(model, tokenizer, questions):
    """Batch right-padded sequences. Read logits at the last real position."""
    rows = [tokenizer.encode(prompt(q), bos=True) for q in questions]
    answers = [[] for _ in questions]
    active = list(range(len(rows)))

    @tf.function(input_signature=[tf.TensorSpec([None, None], tf.int32),
                                  tf.TensorSpec([None], tf.int32)])
    def step(ids, ends):
        logits = tf.gather(model(ids), ends, axis=1, batch_dims=1)
        allowed = tf.range(tf.shape(logits)[1])
        return tf.argmax(tf.where((allowed == 3) | (allowed >= 7), logits, -1e9), -1)

    for _ in range(64):
        pending = []
        for start in range(0, len(active), 12):
            indices = active[start:start+12]
            width = max(len(rows[i]) for i in indices)
            batch = [rows[i] + [0]*(width-len(rows[i])) for i in indices]
            tokens = step(tf.constant(batch), tf.constant([len(rows[i])-1 for i in indices]))
            for i, token in zip(indices, tokens.numpy().tolist()):
                if token != tokenizer.special_ids["<eos>"]:
                    answers[i].append(token)
                    rows[i].append(token)
                    if len(rows[i]) <= model.context:
                        pending.append(i)
        active = pending
        if not active:
            break
    return [tokenizer.decode(ids) for ids in answers]


def evaluate(directory, data):
    info = json.loads((directory / "manifest.json").read_text())
    if info["data_sha256"] != hashlib.sha256(data.read_bytes()).hexdigest():
        raise ValueError("Use the dataset corresponding to this checkpoint")
    path = tf.train.latest_checkpoint(str(directory))
    model, tok = load(directory, MODEL, path)
    pairs = list(facts(data))
    examples = [(qs[i], answer, split) for i, split in [(0, "seen"), (-1, "held_out")]
                for qs, answer in pairs]
    outputs = predict(model, tok, [question for question, _, _ in examples])
    rows = [dict(question=q, expected=a, predicted=p, split=s, exact=p == a)
            for (q, a, s), p in zip(examples, outputs)]
    for split in ("seen", "held_out"):
        print(split, sum(row["exact"] for row in rows if row["split"] == split), "/", len(pairs))
    (directory / "answers.json").write_text(json.dumps(dict(checkpoint=path, rows=rows),
                                                        indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--data", type=Path, default=FACTS)
    args = parser.parse_args()
    evaluate(args.directory, args.data)
