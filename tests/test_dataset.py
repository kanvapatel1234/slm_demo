import numpy as np
import pytest

from nanomind.dataset import build, dataset, pack
from nanomind.tokenizer import Tokenizer


def test_pack():
    assert list(pack([[2, 7, 3], [2, 8, 3]], 3, 0)) == [
        [2, 7, 3, 2], [2, 8, 3, 0]]
    assert list(pack([[2, 7, 3]], 2, 0)) == [[2, 7, 3]]


def test_pipeline(tmp_path, monkeypatch):
    tokenizer = Tokenizer()
    texts = ["A little fox.", "Once upon a time!"] * 8
    monkeypatch.setattr("nanomind.dataset.stories", lambda path: iter(texts))
    build(length=7, root=tmp_path)
    expected = []
    for text in texts:
        ids = tokenizer.encode(text, bos=True, eos=True)
        expected.extend(zip(ids, ids[1:]))

    def pairs(split):
        result = []
        for x, y, w in dataset(split, batch_size=3, root=tmp_path).as_numpy_iterator():
            assert x.shape == y.shape == w.shape and x.shape[1] == 7
            np.testing.assert_array_equal(x[:, 1:], y[:, :-1])
            np.testing.assert_array_equal(w, (y != 0) & (y != 2))
            result.extend(zip(x[w > 0], y[w > 0]))
        return result

    assert pairs("validation") == pairs("test") == expected
    train = pairs("train")
    assert train == pairs("train") and sorted(train) == sorted(expected)
    with pytest.raises(ValueError):
        dataset("unknown", root=tmp_path)
