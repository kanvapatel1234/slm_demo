"""CPU pilot training with held-out validation and resumable epoch checkpoints."""
import argparse
import json
import time
from pathlib import Path

import tensorflow as tf

from .dataset import ROOT, dataset
from .model import NanoMind
from .runtime import configure


def loss_parts(logits, targets, weights):
    losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=targets, logits=logits)
    return tf.reduce_sum(losses * weights), tf.reduce_sum(weights)


def train(output, epochs, batch_size, resume, *, batches_for=dataset, manifest=None,
          initial_model=None, learning_rate=0.0003):
    configure()
    if manifest is None:
        manifest = (ROOT / "manifest.json").read_bytes()
    model = initial_model if initial_model is not None else NanoMind()
    model(tf.zeros([1, 2], tf.int32))
    optimizer = tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=0.1,
                                          global_clipnorm=1.0)
    optimizer.build(model.trainable_variables)
    state = tf.train.Checkpoint(model=model, optimizer=optimizer, epoch=tf.Variable(0))
    saved = output / "manifest.json"
    if resume:
        if saved.read_bytes() != manifest or not tf.train.latest_checkpoint(str(output)):
            raise ValueError("Missing checkpoint or incompatible data manifest")
        state.restore(tf.train.latest_checkpoint(str(output))).assert_consumed()
    else:
        output.mkdir(parents=True, exist_ok=False)
        saved.write_bytes(manifest)
    manager = tf.train.CheckpointManager(state, str(output), max_to_keep=2)
    validation = batches_for("validation", batch_size)

    @tf.function(reduce_retracing=True)
    def update(x, y, w):
        with tf.GradientTape() as tape:
            total, count = loss_parts(model(x, training=True), y, w)
            loss = tf.debugging.check_numerics(total / count, "Nonfinite loss")
        gradients = tape.gradient(loss, model.trainable_variables)
        tf.debugging.assert_all_finite(tf.linalg.global_norm(gradients), "Invalid gradients")
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return total, count

    def evaluate():
        total = count = 0.0
        for x, y, w in validation:
            a, b = loss_parts(model(x), y, w)
            total += float(a)
            count += float(b)
        return total / count

    baseline = evaluate()
    print("Parameters", model.count_params(), "initial validation", baseline, flush=True)
    writer = tf.summary.create_file_writer(str(output / "events"))
    for _ in range(epochs):
        epoch = int(state.epoch.numpy()) + 1
        batches = batches_for("train", batch_size, seed=41 + epoch)
        start = time.monotonic()
        total = count = 0.0
        for i, batch in enumerate(batches, 1):
            a, b = update(*batch)
            total += float(a)
            count += float(b)
            if i % 10 == 0 or i == 1:
                print(f"{i}/{len(batches)} mean loss {total/count:.4f}", flush=True)
        elapsed = time.monotonic() - start
        score = evaluate()
        state.epoch.assign(epoch)
        manager.save(checkpoint_number=epoch)
        metrics = dict(epoch=epoch, train_loss=total/count, validation_before=baseline,
                       validation_loss=score, seconds=elapsed, targets_per_second=count/elapsed)
        with writer.as_default():
            for key, value in metrics.items():
                tf.summary.scalar(key, value, step=epoch)
        with (output / "metrics.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(metrics), file=log)
        print(metrics, flush=True)
        baseline = score
    writer.close()
    return baseline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/tinystories-pilot"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch size must be positive")
    train(args.output, args.epochs, args.batch_size, args.resume)
