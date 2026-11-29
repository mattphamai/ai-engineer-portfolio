import { useState } from "react";
import type { FormEvent } from "react";
import { ask, processTicket } from "./api";
import type { AskResponse, TicketResponse } from "./api";

interface ChatTurn {
  question: string;
  response: AskResponse | null;
  error: string | null;
}

function AskPanel() {
  const [input, setInput] = useState("");
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [busy, setBusy] = useState(false);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const question = input.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);
    const idx = turns.length;
    setTurns((t) => [...t, { question, response: null, error: null }]);
    try {
      const response = await ask(question);
      setTurns((t) => t.map((turn, i) => (i === idx ? { ...turn, response } : turn)));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setTurns((t) => t.map((turn, i) => (i === idx ? { ...turn, error: msg } : turn)));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <h2>Ask the knowledge base</h2>
      <div className="turns">
        {turns.map((turn, i) => (
          <div key={i} className="turn">
            <p className="question">You: {turn.question}</p>
            {turn.response ? (
              <div className="answer">
                <p>{turn.response.answer}</p>
                <p className="meta">
                  engine: {turn.response.provider ?? "?"}
                  {turn.response.latency_ms != null &&
                    ` · ${turn.response.latency_ms} ms`}
                  {turn.response.refused && " · refused (not in the docs)"}
                </p>
                {turn.response.citations.length > 0 && (
                  <ul className="citations">
                    {turn.response.citations.map((c, j) => (
                      <li key={j}>
                        [{j + 1}] {c.source} — {c.snippet.slice(0, 120)}…
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            ) : turn.error ? (
              <p className="error">{turn.error}</p>
            ) : (
              <p className="meta">thinking…</p>
            )}
          </div>
        ))}
      </div>
      <form onSubmit={onSubmit} className="row">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="How do I reset my password?"
          aria-label="Question"
        />
        <button type="submit" disabled={busy}>
          Ask
        </button>
      </form>
    </section>
  );
}

function TicketPanel() {
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [approve, setApprove] = useState(false);
  const [result, setResult] = useState<TicketResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (!title.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await processTicket(title.trim(), body.trim(), approve));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <h2>Run the ticket agent</h2>
      <form onSubmit={onSubmit} className="ticket-form">
        <input
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="Ticket title"
          aria-label="Ticket title"
        />
        <textarea
          value={body}
          onChange={(e) => setBody(e.target.value)}
          placeholder="Ticket details"
          aria-label="Ticket details"
          rows={3}
        />
        <label className="check">
          <input
            type="checkbox"
            checked={approve}
            onChange={(e) => setApprove(e.target.checked)}
          />
          Approve action (human gate — without this the agent only drafts)
        </label>
        <button type="submit" disabled={busy}>
          Process ticket
        </button>
      </form>
      {error && <p className="error">{error}</p>}
      {result && (
        <div className="ticket-result">
          <p>
            <span className={`pill pill-${result.status}`}>{result.status}</span>{" "}
            {result.category} · priority {result.priority}
          </p>
          <p className="draft">{result.draft}</p>
          {result.sources.length > 0 && (
            <p className="meta">sources: {result.sources.join(", ")}</p>
          )}
          <ol className="steps">
            {result.steps.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ol>
        </div>
      )}
    </section>
  );
}

export default function App() {
  return (
    <main className="app">
      <h1>Resolve — Support Console</h1>
      <p className="sub">
        Citation-first answers from the knowledge base, and the support-ops
        agent with its human approval gate. Running on the local engine.
      </p>
      <AskPanel />
      <TicketPanel />
    </main>
  );
}
