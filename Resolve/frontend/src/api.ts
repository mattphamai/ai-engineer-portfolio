// Typed client for the Resolve API. Shapes mirror app/rag.py
// (AskResponse) and the /agent/tickets response in app/main.py.

const API_BASE: string = import.meta.env.VITE_API_BASE ?? "";

export interface Citation {
  source: string;
  chunk_id: string;
  snippet: string;
}

export interface AskResponse {
  question: string;
  answer: string;
  refused: boolean;
  citations: Citation[];
  provider: string | null;
  latency_ms: number | null;
}

export interface TicketResponse {
  ticket: { title: string; body: string };
  category: string;
  priority: string;
  draft: string;
  sources: string[];
  status: "awaiting_approval" | "acted" | "no_evidence";
  action: Record<string, unknown> | null;
  steps: string[];
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`API ${path} failed: ${res.status} ${res.statusText}`);
  }
  return (await res.json()) as T;
}

export function ask(question: string): Promise<AskResponse> {
  return postJson<AskResponse>("/ask", { question, top_k: 5 });
}

export function processTicket(
  title: string,
  body: string,
  approve: boolean,
): Promise<TicketResponse> {
  return postJson<TicketResponse>("/agent/tickets", { title, body, approve });
}
