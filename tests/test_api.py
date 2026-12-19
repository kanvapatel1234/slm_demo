import json

from fastapi.testclient import TestClient

from nanomind import api

client = TestClient(api.app)


def test_health_and_tokenization():
    assert client.get("/health").json() == {"status": "ok"}
    text = " Hello 🌙"
    result = client.post("/tokenize", json={"text": text}).json()
    assert api.tokenizer.decode(result["ids"]) == text
    assert len(result["pieces"]) == result["count"]


def test_invalid_requests():
    for body in ({"prompt": " "}, {"prompt": "a", "temperature": -1},
                 {"prompt": "a", "max_new_tokens": 257}):
        assert client.post("/generate", json=body).status_code == 422
    assert client.get("/model/info", params={"model": "../bad"}).status_code == 404


def test_stream_matches_chat(monkeypatch):
    class Network:
        context = 256

    monkeypatch.setattr(api, "resolve", lambda name: (Network(), {"model": name}))
    monkeypatch.setattr(api, "iter_tokens", lambda *a, **kw: iter(api.tokenizer.encode(" Hi 🌙")))
    body = {"prompt": "A little girl."}
    reply = client.post("/chat", json=body).json()
    response = client.post("/chat/stream", json=body)
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line]
    assert "".join(event["delta"] for event in events) == reply["text"] == " Hi 🌙"
    assert events[-1]["done"] and events[-1]["generated_tokens"] == reply["generated_tokens"]
    raw = client.post("/generate/stream", json=body)
    assert "tinystories-pilot" in raw.text
    assert client.post("/chat", json={"prompt": "hello " * 500}).status_code == 422


def test_metrics_only_exposes_registered_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api, "registry", lambda: {"demo": ("ckpt-1", "story-completion")})
    folder = tmp_path / "checkpoints" / "demo"
    folder.mkdir(parents=True)
    (folder / "metrics.jsonl").write_text('{"epoch": 1}\n{"epoch": 2}\n')
    assert client.get("/metrics?model=demo").json() == [{"epoch": 1}, {"epoch": 2}]
    assert client.get("/metrics?model=../other").status_code == 404
