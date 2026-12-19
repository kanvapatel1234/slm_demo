"""Train and evaluate NanoMind's byte-fallback BPE tokenizer."""
import json
from pathlib import Path

import sentencepiece as spm


PREFIX = Path("tokenizer/tokenizer")
SPECIAL = ("<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>", "<system>")
VOCAB_SIZE = 8192


class Tokenizer:
    def __init__(self, path=PREFIX.with_suffix(".model")):
        self.processor = spm.SentencePieceProcessor(model_file=str(path))
        self.special_ids = {s: self.processor.piece_to_id(s) for s in SPECIAL}
        if list(self.special_ids.values()) != list(range(len(SPECIAL))):
            raise ValueError("Unexpected special token IDs")

    def encode(self, text, *, bos=False, eos=False):
        return self.processor.encode(text, add_bos=bos, add_eos=eos)

    def decode(self, ids):
        return self.processor.decode(list(ids))


def stories(path):
    with path.open(encoding="utf8") as rows:
        for row in rows:
            yield json.loads(row)["text"]


def train(source, prefix=PREFIX):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        sentence_iterator=stories(source), model_prefix=str(prefix),
        model_type="bpe", vocab_size=VOCAB_SIZE, character_coverage=1.0,
        byte_fallback=True, normalization_rule_name="identity",
        add_dummy_prefix=False, remove_extra_whitespaces=False,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        bos_piece=SPECIAL[2], eos_piece=SPECIAL[3],
        user_defined_symbols=list(SPECIAL[4:]),
        shuffle_input_sentence=False, num_threads=1, minloglevel=1,
    )
    return Tokenizer(prefix.with_suffix(".model"))


def evaluate(tokenizer, path):
    documents = words = tokens = 0
    for text in stories(path):
        ids = tokenizer.encode(text)
        if tokenizer.processor.unk_id() in ids or tokenizer.decode(ids) != text:
            raise ValueError(f"Encoding failed for {path} row {documents + 1}")
        documents += 1
        words += len(text.split())
        tokens += len(ids)
    return dict(documents=documents, words=words, tokens=tokens,
                tokens_per_word=round(tokens / words, 3) if words else None)


if __name__ == "__main__":
    data = Path("data/processed")
    tokenizer = train(data / "train.jsonl")
    report = {
        "vocab_size": tokenizer.processor.vocab_size(),
        "special_ids": tokenizer.special_ids,
        "splits": {s: evaluate(tokenizer, data / f"{s}.jsonl")
                   for s in ("train", "validation", "test")},
    }
    result = json.dumps(report, indent=2)
    PREFIX.with_suffix(".json").write_text(result, encoding="utf8")
    print(result)
