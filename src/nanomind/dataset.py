"""Pack stories into fixed-length TFRecords and stream next-token batches."""
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .tokenizer import PREFIX, Tokenizer, stories


SPLITS = ("train", "validation", "test")
ROOT = Path("data/tokenized")
MODEL = PREFIX.with_suffix(".model")


def pack(documents, length, pad):
    """Carry the last token forward so each adjacent pair appears once."""
    if length < 1:
        raise ValueError("length must be positive")
    block = []
    for document in documents:
        for token in document:
            block.append(token)
            if len(block) == length + 1:
                yield block
                block = [token]
    if len(block) > 1:
        yield block + [pad] * (length + 1 - len(block))


def write_split(source, destination, tokenizer, length):
    ids = tokenizer.special_ids
    documents = (tokenizer.encode(text, bos=True, eos=True) for text in stories(source))
    temp = destination.with_suffix(".tmp")
    records = 0
    with tf.io.TFRecordWriter(str(temp)) as writer:
        for block in pack(documents, length, ids["<pad>"]):
            writer.write(np.asarray(block, dtype="<i4").tobytes())
            records += 1
    if not records:
        raise ValueError(f"Empty split: {source}")
    temp.replace(destination)
    return records


def build(length=256, root=ROOT):
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer()
    manifest = root / "manifest.json"
    manifest.unlink(missing_ok=True)
    counts = {}
    for split in SPLITS:
        counts[split] = write_split(Path("data/processed") / f"{split}.jsonl",
                                    root / f"{split}.tfrecord", tokenizer, length)
    info = dict(length=length, records=counts, specials=tokenizer.special_ids,
                model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest())
    manifest.write_text(json.dumps(info, indent=2), encoding="utf8")


def dataset(split, batch_size=8, seed=42, root=ROOT):
    """Return (inputs, targets, loss weights) for one finite epoch."""
    if split not in SPLITS:
        raise ValueError(f"Expected one of {SPLITS}")
    info = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    if info["model_sha256"] != hashlib.sha256(MODEL.read_bytes()).hexdigest():
        raise ValueError("Tokenizer changed. Rebuild the TFRecords.")
    ids = info["specials"]

    def unpack(records):
        block = tf.ensure_shape(tf.io.decode_raw(records, tf.int32),
                                [None, info["length"] + 1])
        targets = block[:, 1:]
        valid = (targets != ids["<pad>"]) & (targets != ids["<bos>"])
        return block[:, :-1], targets, tf.cast(valid, tf.float32)

    ds = tf.data.TFRecordDataset(str(root / f"{split}.tfrecord"))
    count = info["records"][split]
    ds = ds.apply(tf.data.experimental.assert_cardinality(count))
    if split == "train":
        ds = ds.shuffle(min(count, 1024), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).map(unpack).prefetch(1)


if __name__ == "__main__":
    build()
    for name in SPLITS:
        sequences = valid = 0
        batches = dataset(name)
        for x, y, weights in batches:
            sequences += len(x)
            valid += int(tf.reduce_sum(weights))
        print(name, len(batches), "batches,", sequences, "sequences,", valid, "targets")
