import tensorflow as tf
import pytest

from nanomind.model import NanoMind
from nanomind.train import loss_parts


def test_causal_and_gradients():
    model = NanoMind(vocab=32, width=16, heads=2, hidden=32, layers=2, context=4)
    x = tf.constant([[2, 5, 6, 7], [2, 5, 9, 8]])
    with tf.GradientTape() as tape:
        logits = model(x)
        total, count = loss_parts(logits, x, tf.ones_like(x, dtype=tf.float32))
        loss = total / count
    assert logits.shape == (2, 4, 32)
    tf.debugging.assert_near(logits[0, :2], logits[1, :2])
    for grad in tape.gradient(loss, model.trainable_variables):
        assert grad is not None
        tf.debugging.assert_all_finite(grad, "Invalid gradient")
    with pytest.raises(tf.errors.InvalidArgumentError):
        model(tf.zeros([1, 5], tf.int32))


def test_masked_loss():
    total, count = loss_parts(tf.zeros([1, 3, 4]), tf.constant([[3, 2, 0]]),
                              tf.constant([[1., 0., 0.]]))
    tf.debugging.assert_near(total, tf.math.log(4.))
    assert float(count) == 1
