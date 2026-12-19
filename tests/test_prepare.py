import json

from nanomind.prepare import prepare, SPLITS


def test_clean_and_split(tmp_path):
    source = tmp_path / "sample.jsonl"
    output = tmp_path / "processed"
    stories = ["Cafe\u0301  " * 20 + str(i) for i in range(500)]
    stories.extend(["CAFÉ " * 20 + "0", "short", "bad\ufffd " * 20])
    source.write_text("".join(json.dumps({"text": s}) + "\n" for s in stories))
    report = prepare(source, output)
    assert report["filtered"] == 2 and report["duplicates"] == 1
    files = [output / f"{s}.jsonl" for s in SPLITS]
    before = [p.read_bytes() for p in files]
    assert all(before)
    texts = [json.loads(line)["text"] for blob in before for line in blob.splitlines()]
    assert len(set(texts)) == len(texts) == 500
    assert all(t.startswith("Café Café ") for t in texts)
    prepare(source, output)
    assert before == [p.read_bytes() for p in files]
