"""Decoder-only Transformer with a shared embedding and output matrix."""
import tensorflow as tf
from tensorflow import keras


class RMSNorm(keras.layers.Layer):
    def build(self, shape):
        self.scale = self.add_weight(shape=(shape[-1],), initializer="ones")

    def call(self, x):
        return x * tf.math.rsqrt(tf.reduce_mean(x * x, -1, keepdims=True) + 1e-6) * self.scale


def rotate(x, cos, sin):
    a, b = tf.split(x, 2, axis=-1)
    return tf.concat([a * cos - b * sin, b * cos + a * sin], axis=-1)


class Block(keras.layers.Layer):
    def __init__(self, width, heads, hidden, dropout):
        super().__init__()
        self.heads, self.depth = heads, width // heads
        self.attn_norm = RMSNorm()
        self.qkv = keras.layers.Dense(3 * width, use_bias=False)
        self.project = keras.layers.Dense(width, use_bias=False)
        self.ffn_norm = RMSNorm()
        self.expand = keras.layers.Dense(2 * hidden, use_bias=False)
        self.reduce = keras.layers.Dense(width, use_bias=False)
        self.drop = keras.layers.Dropout(dropout)

    def call(self, x, cos, sin, mask, training=False, past=None, cache=False):
        batch, length, width = tf.unstack(tf.shape(x))
        qkv = tf.reshape(self.qkv(self.attn_norm(x)),
                         [batch, length, 3, self.heads, self.depth])
        q, k, v = tf.unstack(tf.transpose(qkv, [2, 0, 3, 1, 4]))
        k = rotate(k, cos, sin)
        if past is not None:
            k = tf.concat([past[0], k], axis=2)
            v = tf.concat([past[1], v], axis=2)
        scores = tf.matmul(rotate(q, cos, sin), k, transpose_b=True)
        probs = tf.nn.softmax(tf.where(mask, scores * self.depth ** -0.5, -1e9))
        context = tf.transpose(tf.matmul(probs, v), [0, 2, 1, 3])
        x = x + self.drop(self.project(tf.reshape(context, [batch, length, width])),
                          training=training)
        gate, value = tf.split(self.expand(self.ffn_norm(x)), 2, axis=-1)
        x = x + self.drop(self.reduce(tf.nn.silu(gate) * value), training=training)
        return (x, (k, v)) if cache else x


class NanoMind(keras.Model):
    def __init__(self, vocab=8192, width=256, heads=4, hidden=704, layers=4,
                 context=256, dropout=0.1):
        super().__init__()
        if width % (2 * heads):
            raise ValueError("Each head must have an even number of dimensions")
        self.embedding = keras.layers.Embedding(vocab, width)
        self.blocks = [Block(width, heads, hidden, dropout) for _ in range(layers)]
        self.norm = RMSNorm()
        self.context = context
        half = width // heads // 2
        frequencies = 10000.0 ** (-tf.range(half, dtype=tf.float32) / half)
        positions = tf.range(context)
        angles = tf.cast(positions[:, None], tf.float32) * frequencies
        self.cos, self.sin = tf.cos(angles), tf.sin(angles)
        self.mask = positions[:, None] >= positions[None, :]

    def call(self, tokens, training=False):
        n = tf.shape(tokens)[1]
        tf.debugging.assert_less_equal(n, self.context)
        x = self.embedding(tokens)
        for block in self.blocks:
            x = block(x, self.cos[:n], self.sin[:n], self.mask[:n, :n], training=training)
        return tf.matmul(self.norm(x), self.embedding.embeddings, transpose_b=True)

    def next_logits(self, tokens, past=None):
        """Append tokens to a per-layer KV cache and score the final position."""
        start = 0 if past is None else tf.shape(past[0][0])[2]
        end = start + tf.shape(tokens)[1]
        tf.debugging.assert_less_equal(end, self.context)
        x = self.embedding(tokens)
        updated = []
        for i, block in enumerate(self.blocks):
            x, pair = block(x, self.cos[start:end], self.sin[start:end],
                            self.mask[start:end, :end], cache=True,
                            past=None if past is None else past[i])
            updated.append(pair)
        return tf.matmul(self.norm(x[:, -1]), self.embedding.embeddings,
                         transpose_b=True), updated
