import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  BookOpen,
  Plus,
  PanelLeft,
  ChartNoAxesCombined,
  Sun,
  Moon,
  ArrowUp,
  Square,
  SlidersHorizontal,
  Boxes,
  Trash2,
  X,
  Feather,
  TreePine,
  KeyRound,
  Stars,
  ChevronDown,
  History,
  Copy,
  Check,
  MessageSquare,
  ArrowUpRight,
} from "lucide-react";
import "@fontsource-variable/dm-sans";
import "@fontsource/lora/400.css";
import "./style.css";
import { Landscape } from "./Landscape";
import Assistant from "./Assistant";

type Run = { model: string; checkpoint: string; task: string };
type Story = {
  id: string;
  prompt: string;
  text: string;
  model: string;
  count?: number;
  stopped?: boolean;
};
type Metric = {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  targets_per_second: number;
};
const settings = {
  temperature: 0.8,
  max_new_tokens: 48,
  top_k: 40,
  top_p: 0.9,
  penalty: 1.1,
  seed: 42,
};
const fields = [
  ["temperature", "Temperature", 0, 2, 0.1],
  ["max_new_tokens", "Max new tokens", 1, 256, 1],
  ["top_k", "Top K", 0, 100, 1],
  ["top_p", "Top P", 0.05, 1, 0.05],
  ["penalty", "Repetition penalty", 1, 2, 0.05],
  ["seed", "Random seed", 0, 999, 1],
] as const;
const starters = [
  [TreePine, "In the forest", "A little fox wandered into a quiet forest."],
  [KeyRound, "A secret door", "Lily found a golden key under her pillow."],
  [Stars, "Among the stars", "One night, a star fell into the garden."],
] as const;
async function request(url: string, body?: object, signal?: AbortSignal) {
  const r = await fetch(url, {
    signal,
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {}),
  });
  if (!r.ok) {
    const error = await r.json().catch(() => ({}));
    throw Error(
      typeof error.detail === "string"
        ? error.detail
        : "Request failed (" + r.status + ")",
    );
  }
  return r;
}
function useData<T>(url: string) {
  const [state, set] = useState<{ value?: T; error?: string }>({});
  useEffect(() => {
    let active = true;
    set({});
    request(url)
      .then((r) => r.json())
      .then((value) => active && set({ value }))
      .catch((e) => active && set({ error: e.message }));
    return () => {
      active = false;
    };
  }, [url]);
  return state;
}
function Stats({ model }: { model: string }) {
  const id = encodeURIComponent(model);
  const info = useData<{
    parameters: number;
    context: number;
    vocabulary: number;
    layers: number;
  }>("/model/info?model=" + id);
  const metrics = useData<Metric[]>("/metrics?model=" + id);
  const rows = metrics.value || [];
  const max = Math.max(
    1,
    ...rows.flatMap((r) => [r.train_loss, r.validation_loss]),
  );
  return (
    <>
      <h2>Training</h2>
      <p>{model}</p>
      {info.value ? (
        <div className="grid grid-cols-2 gap-3 my-5">
          {Object.entries(info.value).map(([key, value]) => (
            <div key={key} className="stat">
              <small>{key}</small>
              <br />
              {value.toLocaleString()}
            </div>
          ))}
        </div>
      ) : (
        info.error || "Loading model…"
      )}
      <h3>Loss by epoch</h3>
      <p>
        {metrics.error ||
          (!rows.length
            ? "No saved metrics yet."
            : "Lower loss means better predictions on this task.")}
      </p>
      {rows.map((r) => (
        <div className="my-4" key={r.epoch}>
          <b>Epoch {r.epoch}</b> · {Math.round(r.targets_per_second)} targets/s
          {(["train_loss", "validation_loss"] as const).map((k) => (
            <div className="bar" key={k}>
              <span>{k === "train_loss" ? "Training" : "Validation"}</span>
              <div>
                <i
                  style={{
                    width: (r[k] / max) * 100 + "%",
                    background:
                      k === "train_loss" ? "var(--accent)" : "#57998d",
                  }}
                />
              </div>
              {r[k].toFixed(3)}
            </div>
          ))}
        </div>
      ))}
    </>
  );
}
function App() {
  const runs = useData<Run[]>("/models");
  const [choice, choose] = useState("story-sft");
  const current =
    runs.value?.find((m) => m.model === choice) || runs.value?.[0];
  const [dark, theme] = useState(localStorage.theme === "dark");
  const [menu, toggle] = useState(innerWidth > 820);
  const [panel, open] = useState("");
  const [config, configure] = useState(settings);
  const [draft, edit] = useState("");
  const [stories, save] = useState<Story[]>(() =>
    JSON.parse(localStorage.stories || "[]"),
  );
  const [active, select] = useState("");
  const story = stories.find((s) => s.id === active);
  const [busy, setBusy] = useState(false);
  const [error, fail] = useState("");
  const [copied, copy] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const [tokens, tokenize] = useState<{ ids: number[]; pieces: string[] }>();
  const [tokenError, tokenFail] = useState("");
  useEffect(() => {
    localStorage.theme = dark ? "dark" : "light";
  }, [dark]);
  useEffect(() => {
    if (!busy) localStorage.stories = JSON.stringify(stories);
  }, [stories, busy]);
  useEffect(() => {
    const close = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        open("");
        if (innerWidth <= 820) toggle(false);
      }
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, []);
  const inspect = draft || story?.prompt || "";
  useEffect(() => {
    let live = true;
    tokenize(undefined);
    tokenFail("");
    if (!inspect) return;
    const timer = setTimeout(
      () =>
        request("/tokenize", { text: inspect })
          .then((r) => r.json())
          .then((t) => live && tokenize(t))
          .catch((e) => live && tokenFail(e.message)),
      220,
    );
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [inspect]);
  function navigate(id = "") {
    select(id);
    fail("");
    edit("");
    copy(false);
    if (innerWidth <= 820) toggle(false);
    if (!id) input.current?.focus();
  }
  async function send() {
    if (busy || !current || !draft.trim()) return;
    const prompt = draft.trim(),
      id = crypto.randomUUID();
    const abort = new AbortController();
    controller.current = abort;
    setBusy(true);
    fail("");
    copy(false);
    select(id);
    edit("");
    save((old) =>
      [{ prompt, id, model: current.model, text: "" }, ...old].slice(0, 100),
    );
    const patch = (changes: Partial<Story>) =>
      save((old) => old.map((s) => (s.id === id ? { ...s, ...changes } : s)));
    let text = "";
    try {
      const response = await request(
        current.task === "next-sentence-v1"
          ? "/chat/stream"
          : "/generate/stream",
        { model: current.model, prompt, ...config },
        abort.signal,
      );
      const reader = response
        .body!.pipeThrough(new TextDecoderStream())
        .getReader();
      let buffer = "",
        finished = false;
      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += chunk.value;
        const lines = buffer.split("\n");
        buffer = lines.pop()!;
        for (const line of lines)
          if (line.startsWith("data: ")) {
            const event = JSON.parse(line.slice(6));
            text += event.delta;
            finished = event.done;
            patch({ text, count: event.generated_tokens });
          }
      }
      if (!finished) throw Error("Stream ended early.");
    } catch (e) {
      if (abort.signal.aborted) patch({ stopped: true });
      else {
        fail((e as Error).message);
        edit(prompt);
        save((old) => old.filter((s) => s.id !== id));
        select("");
      }
    } finally {
      setBusy(false);
      controller.current = null;
    }
  }
  return (
    <div className={"app " + (dark ? "dark " : "") + (menu ? "shown" : "")}>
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
                <BookOpen />
                NanoMind
              </b>
              <button title="Close sidebar" onClick={() => toggle(false)}>
                <PanelLeft />
              </button>
            </div>
            <button className="new" disabled={busy} onClick={() => navigate()}>
              <Plus />
              New story
            </button>
            <small className="mt-7 mb-3">Recent stories</small>
            <div className="grow overflow-auto">
              {!stories.length && (
                <p className="empty">
                  <History />
                  Your stories will appear here.
                </p>
              )}
              {stories.map((s) => (
                <div
                  className={"row " + (active === s.id ? "selected" : "")}
                  key={s.id}
                >
                  <button disabled={busy} onClick={() => navigate(s.id)}>
                    <MessageSquare />
                    <span className="truncate">{s.prompt}</span>
                  </button>
                  <button
                    disabled={busy}
                    title="Delete story"
                    onClick={() => {
                      save(stories.filter((v) => v.id !== s.id));
                      if (s.id === active) navigate();
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
            </div>
            <button
              className="nav"
              disabled={!current}
              onClick={() => open("stats")}
            >
              <ChartNoAxesCombined />
              Training dashboard
            </button>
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
          <label className="picker">
            <Boxes />
            <select
              aria-label="Model"
              disabled={busy}
              value={current?.model || ""}
              onChange={(e) => choose(e.target.value)}
            >
              {runs.value?.map((r) => (
                <option key={r.model}>{r.model}</option>
              ))}
            </select>
            <ChevronDown />
          </label>
          <span className="status ml-auto">
            <i className={current ? "online" : ""} />
            {current ? "Local model" : runs.error ? "Offline" : "Connecting"}
          </span>
          <button title="Generation settings" onClick={() => open("settings")}>
            <SlidersHorizontal />
          </button>
        </header>
        <section className={story ? "reading" : ""}>
          {story ? (
            <article>
              <small>{story.model}</small>
              <h1>{story.prompt}</h1>
              <p aria-live="polite">
                {story.text ||
                  (busy
                    ? "Writing…"
                    : story.stopped
                      ? ""
                      : "No continuation generated.")}
              </p>
              <div className="flex items-center gap-3">
                <span>
                  {story.stopped
                    ? "Stopped"
                    : busy
                      ? "Generating…"
                      : (story.count ?? 0) + " tokens"}
                </span>
                <button
                  title="Copy story"
                  onClick={async () => {
                    await navigator.clipboard.writeText(
                      story.prompt + " " + story.text.trim(),
                    );
                    copy(true);
                  }}
                >
                  {copied ? <Check /> : <Copy />}
                </button>
                <button
                  disabled={busy}
                  onClick={() => {
                    edit(story.prompt);
                    input.current?.focus();
                  }}
                >
                  Reuse opening
                </button>
              </div>
            </article>
          ) : (
            <>
              <Landscape />
              <h1>Where does your story begin?</h1>
              <p>
                {current?.task === "next-sentence-v1"
                  ? "Write an opening and let NanoMind suggest the next sentence."
                  : "Start a story and let NanoMind continue it."}
              </p>
            </>
          )}
          <div className="composer">
            <textarea
              aria-label="Story opening"
              maxLength={4096}
              disabled={busy}
              ref={input}
              placeholder="Once upon a time..."
              value={draft}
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
            <div className="flex items-center justify-between">
              <button onClick={() => open("tokens")}>
                <Boxes />
                {tokens?.ids.length || 0} tokens
              </button>
              <button
                className="send"
                title={busy ? "Stop generation" : "Send opening"}
                disabled={!busy && (!draft.trim() || !current)}
                onClick={() => (busy ? controller.current?.abort() : send())}
              >
                {busy ? <Square fill="currentColor" /> : <ArrowUp />}
              </button>
            </div>
          </div>
          {(error || runs.error || runs.value?.length === 0) && (
            <p role="alert">
              {error || runs.error || "No local checkpoints found."}
            </p>
          )}
          {!story && (
            <>
              <div className="label">
                <Feather />
                Try a story starter
              </div>
              <div className="starters">
                {starters.map(([Icon, name, text]) => (
                  <button
                    key={name}
                    onClick={() => {
                      edit(text);
                      input.current?.focus();
                    }}
                  >
                    <div>
                      <Icon />
                      <ArrowUpRight />
                    </div>
                    <b>{name}</b>
                    <span>{text}</span>
                  </button>
                ))}
              </div>
            </>
          )}
        </section>
        <footer>
          Each opening is independent · History stays in this browser
        </footer>
      </main>
      {panel && (
        <div
          className="overlay"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) open("");
          }}
        >
          <div
            className="dialog"
            role="dialog"
            aria-modal="true"
            aria-label={panel}
          >
            <button
              autoFocus
              className="float-right"
              title="Close"
              onClick={() => open("")}
            >
              <X />
            </button>
            {panel === "stats" && current && <Stats model={current.model} />}
            {panel === "settings" && (
              <>
                <h2>Generation settings</h2>
                <p>Applies to your next opening</p>
                {fields.map(([key, name, min, max, step]) => (
                  <label key={key} className="block my-5">
                    {name}
                    <b className="float-right">{config[key]}</b>
                    <input
                      type="range"
                      min={min}
                      max={max}
                      step={step}
                      value={config[key]}
                      onChange={(e) =>
                        configure({ ...config, [key]: +e.target.value })
                      }
                    />
                  </label>
                ))}
                <button onClick={() => configure(settings)}>
                  Reset defaults
                </button>
              </>
            )}
            {panel === "tokens" && (
              <>
                <h2>Opening tokens</h2>
                <p>
                  {tokenError ||
                    (!inspect
                      ? "Type an opening to see its tokens."
                      : "Raw text only · excludes the instruction and special tokens")}
                </p>
                <div className="flex flex-wrap gap-2 mt-5">
                  {tokens?.pieces.map((v, i) => (
                    <span className="piece" key={i}>
                      {v} <b>{tokens.ids[i]}</b>
                    </span>
                  ))}
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  location.hash === "#stories" ? <App /> : <Assistant />,
);
