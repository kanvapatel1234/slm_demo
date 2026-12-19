import numpy as np
import tensorflow as tf

from nanomind.generate import generate, sample
from nanomind.model import NanoMind


def test_cache_and_window():
    model = NanoMind(vocab=16, width=16, heads=2, hidden=32, layers=2, context=4)
    ids = tf.constant([[2, 7, 8, 9]])
    expected = model(ids)
    first, cache = model.next_logits(ids[:, :3])
    last, _ = model.next_logits(ids[:, 3:], cache)
    tf.debugging.assert_near(first, expected[:, 2], atol=1e-5)
    tf.debugging.assert_near(last, expected[:, 3], atol=1e-5)

    class Stub:
        special_ids = {"<eos>": -1}
        def encode(self, text, bos):
            return [2, 8, 9, 10, 11]
        def decode(self, tokens):
            return tokens

    tok = Stub()
    result = generate(model, tok, "", temperature=0, penalty=1, max_new_tokens=3)
    for i in range(5, 8):
        scores = model(tf.constant([result[i-4:i]]))[0, -1].numpy()
        scores[[0, 1, 2, 4, 5, 6]] = -np.inf
        assert result[i] == scores.argmax()


def test_sampling():
    scores = [99, 99, 99, 0, 99, 99, 99, 4, 3]
    rng = np.random.default_rng(1)
    assert sample(scores, [7], rng, 0, 0, 1, 2) == 8
    assert sample(scores, [2], rng, 1, 1, 1, 1) == 7
    assert sample(scores, [2], rng, 1, 0, 0.1, 1) == 7
