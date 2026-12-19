from nanomind.api import match_question
from nanomind.qa import encode, facts, prompt
from nanomind.tokenizer import Tokenizer


def test_training_only_masks_prompt():
    tok = Tokenizer()
    x, y, weights = encode(tok, "What is Python?", "A language.")
    first = weights.index(1.)
    assert x[first] == tok.special_ids["<assistant>"]
    assert sum(weights) == len(y[first:])
    assert tok.decode(y[first:]) == "A language."
    assert y[-1] == tok.special_ids["<eos>"]


def test_question_matching():
    groups = [qs[:-1] for qs, _ in facts()]
    assert match_question("Please explain Python!", groups) == "What is Python?"
    assert match_question("What is the capital of Mexico?", groups) is None
    assert match_question("What is 64 plus 12?", groups) is None
    assert prompt(" WHAT IS Python?") == prompt("what is python")
