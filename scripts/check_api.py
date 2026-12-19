"""Exercise both real local checkpoints on an ephemeral loopback port."""
import json
import socket
import sys
import threading
import time

import httpx
import uvicorn

from nanomind.api import app


def check(client):
    assert client.get("/health").raise_for_status().json()["status"] == "ok"
    print(client.get("/models").raise_for_status().json())
    print(client.get("/model/info").raise_for_status().json())
    body = {"prompt": "Lily saw a bird.", "max_new_tokens": 8}
    print(client.post("/tokenize", json={"text": body["prompt"]}).raise_for_status().json())
    print(client.post("/generate", json=body).raise_for_status().json())
    reply = client.post("/chat", json=body).raise_for_status().json()
    print(reply)
    with client.stream("POST", "/chat/stream", json=body) as response:
        response.raise_for_status()
        events = [json.loads(line[6:]) for line in response.iter_lines() if line]
    assert events[-1]["done"]
    assert "".join(event["delta"] for event in events) == reply["text"]
    print("Streaming matches chat", len(events), "events")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.05)
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False) as client:
                check(client)
        finally:
            server.should_exit = True
            thread.join(timeout=10)
