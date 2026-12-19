"""Prepare a small, reproducible sample of TinyStories training rows."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import unicodedata
from urllib.request import urlopen

SOURCE = ("https://datasets-server.huggingface.co/rows?"
          "dataset=roneneldan%2FTinyStories&config=default&split=train")
SPLITS = ("train", "validation", "test")


def download(path, count):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    with temp.open("w", encoding="utf8", newline="\n") as out:
        offset = 0
        while offset < count:
            url = f"{SOURCE}&offset={offset}&length={min(100, count-offset)}"
            with urlopen(url, timeout=60) as response:
                rows = json.load(response)["rows"]
            if not rows:
                raise ValueError("Dataset ended before requested sample size")
            for row in rows:
                if row["row_idx"] != offset or row.get("truncated_cells"):
                    raise ValueError(f"Incomplete row at {offset}")
                out.write(json.dumps({"text": row["row"]["text"]}) + "\n")
                offset += 1
    temp.replace(path)


def prepare(source, output):
    if source.resolve().parent == output.resolve():
        raise ValueError("Keep raw input outside the output directory")
    output.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = Counter(dict.fromkeys(SPLITS, 0))
    histogram = Counter()
    checksum = hashlib.sha256()
    with ExitStack() as stack:
        files = {s: stack.enter_context((output / f"{s}.jsonl").open(
            "w", encoding="utf8", newline="\n")) for s in SPLITS}
        for line in stack.enter_context(source.open("rb")):
            checksum.update(line)
            counts["input"] += 1
            raw = json.loads(line)["text"]
            text = " ".join(unicodedata.normalize("NFC", raw).split())
            words = len(text.split())
            if words < 20 or "\ufffd" in text or not text.isprintable() or not any(c.isalpha() for c in text):
                counts["filtered"] += 1
                continue
            digest = hashlib.sha256(text.casefold().encode()).digest()
            if digest in seen:
                counts["duplicates"] += 1
                continue
            seen.add(digest)
            bucket = int.from_bytes(digest[:4], "big") % 100
            split = "train" if bucket < 90 else "validation" if bucket < 95 else "test"
            files[split].write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            counts[split] += 1
            counts["words"] += words
            histogram[min(words // 100, 5)] += 1
    report = dict(counts, source=str(source), sha256=checksum.hexdigest(),
                  word_bins=histogram)
    (output / "stats.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(dict(counts))
    for i in range(6):
        label = f"{100*i}-{100*i+99}" if i < 5 else "500+"
        print(f"{label:8} {histogram[i]:5} " + "#" * round(
            40 * histogram[i] / max(1, max(histogram.values()))))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    source = args.input or Path(f"data/raw/tinystories-{args.limit}.jsonl")
    if not args.input and not source.exists():
        download(source, args.limit)
    prepare(source, args.output)
