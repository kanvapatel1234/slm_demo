import math

import pytest
import tensorflow as tf

from nanomind.evaluate import score, trigrams


def test_metrics_weight_tokens_across_batches():
    def uniform(x, training):
        assert not training
        return tf.zeros([1, 3, 2])

    y = tf.constant([[0, 1, 1]])
    report = score(uniform, [(y, y, tf.constant([[1., 0., 0.]])),
                             (y, y, tf.constant([[1., 1., 1.]]))])
    assert report["targets"] == 4
    assert report["accuracy"] == 0.5
    assert report["loss"] == pytest.approx(math.log(2))
    assert report["perplexity"] == pytest.approx(2)
    with pytest.raises(ValueError):
        score(uniform, [])


def test_duplicate_trigrams():
    assert trigrams([1, 2]) == (0, 0)
    assert trigrams([1, 2, 3, 1, 2, 3]) == (1, 4)
