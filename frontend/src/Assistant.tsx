import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  Bot,
  Check,
  Code2,
  Copy,
  GraduationCap,
  Lightbulb,
  MessageSquare,
  Moon,
  PanelLeft,
  Plus,
  Square,
  Sun,
  Trash2,
} from "lucide-react";

type Turn = { question: string; answer: string; stopped?: boolean };
type Chat = { id: string; turns: Turn[] };
const examples = [
  [GraduationCap, "Learn", "How does a solar eclipse happen?"],
  [Code2, "Code", "What is a Python dictionary?"],
  [Lightbulb, "Explore", "Why does bread rise when we add yeast?"],
] as const;

export default function Assistant() {
  const [chats, save] = useState<Chat[]>(() =>
    JSON.parse(localStorage.qaChats || "[]"),
  );
  const [active, select] = useState("");
  const [draft, edit] = useState("");
  const [dark, theme] = useState(localStorage.theme === "dark");
  const [menu, toggle] = useState(innerWidth > 820);
  const [model, setModel] = useState("");
  const [questions, setQuestions] = useState<string[]>([]);
  const [error, fail] = useState("");
  const [busy, setBusy] = useState(false);
  const [copied, copy] = useState(-1);
  const abort = useRef<AbortController | null>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const thread = useRef<HTMLDivElement>(null);
  const turns = chats.find((c) => c.id === active)?.turns || [];
  useEffect(() => {
    fetch("/qa/info")
      .then(async (r) => {
        if (!r.ok)
          throw Error("Q&A model unavailable. Check the local server.");
        const info = await r.json();
        setModel(info.model);
        setQuestions(info.questions);
      })
      .catch((e) => fail(e.message));
  }, []);
  useEffect(() => {
    localStorage.theme = dark ? "dark" : "light";
  }, [dark]);
  useEffect(() => {
    if (!busy)
      try {
        localStorage.qaChats = JSON.stringify(chats);
      } catch {
        fail(
          "Browser storage full. Delete older chats to save this conversation.",
        );
      }
  }, [busy, chats]);
  useEffect(() => {
    if (thread.current) thread.current.scrollTop = thread.current.scrollHeight;
  }, [active, turns.length]);
  function navigate(id = "") {
    select(id);
    edit("");
    copy(-1);
    if (model) fail("");
    if (innerWidth <= 820) toggle(false);
    input.current?.focus();
  }
  async function send() {
    const question = draft.trim();
    if (!question || busy || !model) return;
    const id = active || crypto.randomUUID();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setBusy(true);
    fail("");
    edit("");
    select(id);
    copy(-1);
    let answer = "";
    function update(stopped = false) {
      const next = { id, turns: [...turns, { question, answer, stopped }] };
      save((old) => [next, ...old.filter((c) => c.id !== id)].slice(0, 60));
    }
    update();
    try {
      const res = await fetch("/qa/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          question,
        }),
      });
      if (!res.ok) {
        const detail = (await res.json()).detail;
        throw Error(
          typeof detail === "string"
            ? detail
            : "Could not process this question. Try a shorter message.",
        );
      }
      const reader = res.body!.pipeThrough(new TextDecoderStream()).getReader();
      let buffer = "",
        done = false;
      while (true) {
        const part = await reader.read();
        if (part.done) break;
        buffer += part.value;
        const lines = buffer.split("\n");
        buffer = lines.pop()!;
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const event = JSON.parse(line.slice(6));
          if (event.error) throw Error(event.error);
          const el = thread.current;
          const follow =
            el && el.scrollHeight - el.scrollTop - el.clientHeight < 95;
          answer += event.delta || "";
          done = event.done;
          update();
          if (follow)
            requestAnimationFrame(() => {
              el.scrollTop = el.scrollHeight;
            });
        }
      }
      if (!done) throw Error("The connection ended early.");
    } catch (e) {
      update(true);
      if (!ctrl.signal.aborted) {
        fail((e as Error).message);
        edit(question);
      }
    } finally {
      setBusy(false);
      abort.current = null;
    }
  }
  return (
    <div className={"app qa " + (dark ? "dark" : "")}>
      {menu && (
        <>
          <button
            aria-label="Dismiss sidebar"
            className="mobileShade"
            onClick={() => toggle(false)}
          />
          <aside>
            <div className="flex items-center justify-between">
              <b className="brand">
                <Bot />
                NanoMind
              </b>
              <button title="Close sidebar" onClick={() => toggle(false)}>
                <PanelLeft />
              </button>
            </div>
            <button className="new" disabled={busy} onClick={() => navigate()}>
              <Plus />
              New chat
            </button>
            <small className="mt-7 mb-3">Recent chats</small>
            <div className="grow overflow-auto">
              {!chats.length && (
                <p className="empty">Your questions will appear here.</p>
              )}
              {chats.map((c) => (
                <div
                  key={c.id}
                  className={"row " + (active === c.id ? "selected" : "")}
                >
                  <button disabled={busy} onClick={() => navigate(c.id)}>
                    <MessageSquare />
                    <span className="truncate">{c.turns[0].question}</span>
                  </button>
                  <button
                    title="Delete chat"
                    disabled={busy}
                    onClick={() => {
                      save(chats.filter((x) => x.id !== c.id));
                      if (active === c.id) navigate();
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
            </div>
            <button className="nav" onClick={() => theme(!dark)}>
              {dark ? <Sun /> : <Moon />}
              {dark ? "Light" : "Dark"} mode
            </button>
          </aside>
        </>
      )}
      <main>
        <header>
          {!menu && (
            <button title="Open sidebar" onClick={() => toggle(true)}>
              <PanelLeft />
            </button>
          )}
          <b className="truncate">{model || "NanoMind"}</b>
          <span className="status ml-auto">
            <i className={model ? "online" : ""} />
            {model ? "Local SLM" : "Connecting"}
          </span>
        </header>
        {!turns.length ? (
          <section>
            <Bot className="assistant-icon" />
            <h1>What would you like to know?</h1>
            <p>Try a question from your local training set. Each question is answered independently.</p>
            <div className="starters mt-8">
              {examples.map(([Icon, name, text]) => (
                <button
                  key={name}
                  onClick={() => {
                    edit(text);
                    input.current?.focus();
                  }}
                >
                  <div>
                    <Icon />
                  </div>
                  <b>{name}</b>
                  <span>{text}</span>
                </button>
              ))}
            </div>
            <details className="mt-5 text-left">
              <summary className="cursor-pointer">Browse {questions.length} trained questions</summary>
              {questions.map(q=><button key={q} className="text-left" onClick={()=>{edit(q);input.current?.focus()}}>{q}</button>)}
            </details>
          </section>
        ) : (
          <div className="thread" ref={thread}>
            {turns.map((t, i) => (
              <div className="exchange" key={i}>
                <div className="question">{t.question}</div>
                <div className="flex items-center gap-2">
                  <Bot />
                  <b>NanoMind</b>
                  {t.answer && (
                    <button
                      title="Copy answer"
                      onClick={async () => {
                        await navigator.clipboard.writeText(t.answer);
                        copy(i);
                      }}
                    >
                      {copied === i ? <Check /> : <Copy />}
                    </button>
                  )}
                </div>
                <div className="answer">
                  {t.answer || (!t.stopped && busy ? "Thinking…" : "")}
                </div>
                {t.stopped && <small>Stopped</small>}
              </div>
            ))}
          </div>
        )}
        <div className="ask">
          {error && <p role="alert">{error}</p>}
          <div className="composer flex items-center">
            <textarea
              ref={input}
              aria-label="Question"
              placeholder="Ask a question…"
              value={draft}
              maxLength={4096}
              onChange={(e) => edit(e.target.value)}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing
                ) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            <button
              title={busy ? "Stop generation" : "Send question"}
              className="send shrink-0"
              disabled={!busy && (!model || !draft.trim())}
              onClick={() => (busy ? abort.current?.abort() : send())}
            >
              {busy ? <Square /> : <ArrowUp />}
            </button>
          </div>
          <footer>
            Runs locally · Answers can be wrong · Verify important facts
          </footer>
        </div>
      </main>
    </div>
  );
}
