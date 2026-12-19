"""Local NanoMind inference service."""
import json
import os
import re
from pathlib import Path
from threading import Lock

import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .dataset import MODEL
from .finetune import BASE, DEFAULT, prompt
from .generate import iter_tokens, load
from .tokenizer import Tokenizer
from .qa import prompt as qa_prompt, FACTS

app = FastAPI(title="NanoMind", description="Local story completion and next-sentence generation")
tokenizer = Tokenizer(MODEL)
cache = {}
load_lock = Lock()


class Text(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    text: str = Field(min_length=1, max_length=8192)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=4096, examples=["Lily found a key."])
    model: str | None = None
    max_new_tokens: int = Field(48, ge=1, le=256)
    temperature: float = Field(0.8, ge=0, le=5)
    top_k: int = Field(40, ge=0, le=8192)
    top_p: float = Field(0.9, gt=0, le=1)
    penalty: float = Field(1.1, ge=1, le=5)
    seed: int = Field(42, ge=0, le=2**32-1)


def registry():
    runs = {}
    for manifest in sorted(Path("checkpoints").glob("*/manifest.json")):
        folder = manifest.parent
        path = tf.train.latest_checkpoint(str(folder))
        if path:
            info = json.loads(manifest.read_text(encoding="utf8"))
            runs[folder.name] = (path, info.get("task", "story-completion"))
    return runs


def resolve(name):
    entry = registry().get(name)
    if entry is None:
        raise HTTPException(404, "Unknown model. See /models for available runs.")
    path, task = entry
    with load_lock:
        if path not in cache:
            try:
                model, _ = load(Path("checkpoints") / name, MODEL, path)
            except (ValueError, AssertionError, OSError, tf.errors.OpError) as error:
                raise HTTPException(409, "Check the checkpoint and tokenizer compatibility.") from error
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[path] = model
        return cache[path], dict(model=name, checkpoint=Path(path).name, task=task)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():
    return [{"model": name, "checkpoint": Path(path).name, "task": task}
            for name, (path, task) in registry().items()]


@app.get("/model/info")
def info(model: str = BASE.name):
    network, metadata = resolve(model)
    return dict(**metadata, parameters=network.count_params(), context=network.context,
                vocabulary=tokenizer.processor.vocab_size(), layers=len(network.blocks))


@app.post("/tokenize")
def tokenize(body: Text):
    ids = tokenizer.encode(body.text)
    return dict(ids=ids, count=len(ids), pieces=[tokenizer.processor.id_to_piece(i) for i in ids])


def prepare(body, chat):
    name = body.model or (DEFAULT.name if chat else BASE.name)
    network, metadata = resolve(name)
    text = prompt(body.prompt) if chat else body.prompt
    if len(tokenizer.encode(text, bos=True)) > network.context:
        raise HTTPException(422, "Prompt including template exceeds the context window")
    options = body.model_dump(exclude={"model", "prompt"})
    return metadata, iter_tokens(network, tokenizer, text, **options)


def complete(body, chat):
    metadata, tokens = prepare(body, chat)
    ids = list(tokens)
    return dict(**metadata, text=tokenizer.decode(ids), generated_tokens=len(ids))


@app.post("/generate")
def generate(body: Request):
    """Return only the new continuation."""
    return complete(body, False)


@app.post("/chat")
def chat(body: Request):
    """Write a next sentence for one independent opening."""
    return complete(body, True)


def events(metadata, tokens):
    ids = []
    sent = 0
    for token in tokens:
        ids.append(token)
        # Wait for incomplete UTF-8 byte fallback pieces before sending a delta.
        text = tokenizer.decode(ids).rstrip("\ufffd")
        if len(text) > sent:
            yield "data: " + json.dumps({"delta": text[sent:]}) + "\n\n"
            sent = len(text)
    result = dict(**metadata, done=True, generated_tokens=len(ids),
                  delta=tokenizer.decode(ids)[sent:])
    yield "data: " + json.dumps(result) + "\n\n"


@app.post("/chat/stream")
def stream(body: Request):
    """Stream JSON text deltas as server-sent events."""
    return StreamingResponse(events(*prepare(body, True)), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.post("/generate/stream")
def stream_base(body: Request):
    return StreamingResponse(events(*prepare(body, False)), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.get("/metrics")
def metrics(model: str = BASE.name):
    if model not in registry():
        raise HTTPException(404, "Unknown run")
    path = Path("checkpoints") / model / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


QA_RUN = os.environ.get("NANOMIND_QA_RUN", "qa")
QA_DATA = Path(os.environ.get("NANOMIND_QA_DATA", FACTS))


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4096)


def qa_questions():
    import hashlib
    entry = registry().get(QA_RUN)
    if not entry or entry[1] != "qa-v1":
        raise HTTPException(503, "Train the NanoMind Q&A checkpoint first.")
    manifest = Path("checkpoints") / QA_RUN / "manifest.json"
    raw = QA_DATA.read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads(manifest.read_text())["data_sha256"]:
        raise HTTPException(409, "The Q&A dataset changed. Train a matching checkpoint.")
    return [json.loads(line)["questions"][:-1] for line in raw.decode("utf8").splitlines() if line.strip()]


def topic(text):
    ignore = set("what is are a an the do does please explain tell me about how can you define of in for".split())
    return tuple(w for w in re.findall(r"\w+", text.casefold()) if w not in ignore)


def match_question(text, groups):
    # Use training questions only. No validation phrasings or answer strings.
    for group in groups:
        if any(qa_prompt(q) == qa_prompt(text) for q in group):
            return group[0]
    words = topic(text)
    matches = [group[0] for group in groups if words and any(topic(q) == words for q in group)]
    return matches[0] if len(matches) == 1 else None


@app.get("/qa/info")
def qa_info():
    return {"model": "NanoMind · Q&A", "questions": [g[0] for g in qa_questions()]}


@app.post("/qa/stream")
def qa_stream(body: Question):
    question = match_question(body.question, qa_questions())
    if question is None:
        message = "I don't recognize this question yet. Try a question from the training list or add a new example and retrain me."
        event = dict(delta=message, done=True, supported=False)
        return StreamingResponse(iter(["data: " + json.dumps(event) + "\n\n"]),
                                 media_type="text/event-stream")
    network, metadata = resolve(QA_RUN)
    tokens = iter_tokens(network, tokenizer, qa_prompt(question), temperature=0,
                         penalty=1, max_new_tokens=64)
    return StreamingResponse(events(metadata, tokens), media_type="text/event-stream")


if Path("frontend/dist/index.html").is_file():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="studio")
