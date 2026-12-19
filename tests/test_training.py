import tensorflow as tf

from nanomind.runtime import configure


def test_next_token_learning():
    configure()
    tokens = tf.constant([[0, 1, 2, 3, 0]])
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(4, 8),
        tf.keras.layers.Dense(4),
    ])
    objective = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=0.05)
    writer = tf.summary.create_file_writer("logs/smoke")
    losses = []
    with writer.as_default():
        for step in range(20):
            with tf.GradientTape() as tape:
                logits = model(tokens[:, :-1])
                loss = objective(tokens[:, 1:], logits)
            tf.debugging.assert_all_finite(loss, "Invalid loss")
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            tf.summary.scalar("loss", loss, step=step)
            losses.append(float(loss))
    writer.close()
    print(f"Loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    assert losses[-1] < losses[0] / 2
