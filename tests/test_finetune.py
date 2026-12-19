from nanomind.finetune import example, prompt
from nanomind.tokenizer import Tokenizer


def test_only_answer_and_eos_receive_loss():
    tok = Tokenizer()
    x, y, weights = example(tok, "A bird sang. Lily smiled! They played.")
    first = weights.index(1.)
    assert x[:first+1] == tok.encode(prompt("A bird sang."), bos=True)
    assert x[first] == tok.special_ids["<assistant>"]
    assert y[first:] == tok.encode("Lily smiled!", eos=True)
    assert len(weights) == len(x) == len(y)
    assert weights == [0.] * first + [1.] * (len(x) - first)
    assert x[1:] == y[:-1]


def test_skip_incomplete_and_oversized_pairs():
    tok = Tokenizer()
    assert example(tok, "Only one sentence.") is None
    assert example(tok, "Hello! An incomplete ending") is None
    assert example(tok, "A cat ran. " + "Very " * 400 + "far.") is None
