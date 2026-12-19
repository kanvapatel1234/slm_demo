import pytest

from nanomind.tokenizer import SPECIAL, Tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer()


def test_vocabulary(tokenizer):
    assert tokenizer.processor.vocab_size() == 8192
    assert tokenizer.special_ids == dict(zip(SPECIAL, range(7)))
    for i, role in enumerate(SPECIAL[4:], 4):
        assert tokenizer.encode(role) == [i]


@pytest.mark.parametrize("text", ["", "  A  story.\n", "हैलो 🌙 café 中文", "e\u0301"])
def test_round_trip(tokenizer, text):
    ids = tokenizer.encode(text, bos=True, eos=True)
    assert ids[0] == 2 and ids[-1] == 3
    assert 1 not in ids
    assert tokenizer.decode(ids) == text
