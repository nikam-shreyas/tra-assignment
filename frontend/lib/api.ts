export type Source = {
  id: string;
  doc_id: string;
  title: string;
  heading: string;
  snippet: string;
};

export type ChatResponse = {
  answer: string;
  sources: Source[];
  grounded: boolean;
};

export type ChatResult = ChatResponse & {
  /** True when the previous session had lapsed and a new one was started. */
  sessionRenewed: boolean;
};

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") ||
  "http://localhost:8000";

const SESSION_ID_STORAGE_KEY = "tra.session.id";
const SESSION_KEY_STORAGE_KEY = "tra.session.key";

// The backend retries a failing provider up to llm_max_retries times, each with
// its own timeout, so a dead provider can hold a request open far longer than a
// person will wait. Without this ceiling the UI sits on "Thinking…" forever.
const REQUEST_TIMEOUT_MS = 45_000;

type SessionCredentials = {
  sessionId: string;
  sessionKey: string;
};

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/**
 * Session credentials live in sessionStorage, not localStorage: they should not
 * outlive the tab, and a conversation is not meant to be resumed days later.
 */
function loadSession(): SessionCredentials | null {
  if (typeof window === "undefined") {
    return null;
  }
  const sessionId = window.sessionStorage.getItem(SESSION_ID_STORAGE_KEY);
  const sessionKey = window.sessionStorage.getItem(SESSION_KEY_STORAGE_KEY);
  return sessionId && sessionKey ? { sessionId, sessionKey } : null;
}

function storeSession({ sessionId, sessionKey }: SessionCredentials): void {
  if (typeof window === "undefined") {
    return;
  }
  window.sessionStorage.setItem(SESSION_ID_STORAGE_KEY, sessionId);
  window.sessionStorage.setItem(SESSION_KEY_STORAGE_KEY, sessionKey);
}

export function clearSession(): void {
  if (typeof window === "undefined") {
    return;
  }
  window.sessionStorage.removeItem(SESSION_ID_STORAGE_KEY);
  window.sessionStorage.removeItem(SESSION_KEY_STORAGE_KEY);
}

async function withTimeout<T>(
  run: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    return await run(controller.signal);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError(
        "The assistant took too long to respond. Please try again.",
        408,
      );
    }
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

async function readError(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string") {
      return body.detail;
    }
    // FastAPI validation errors arrive as a list of objects.
    if (Array.isArray(body?.detail) && typeof body.detail[0]?.msg === "string") {
      return body.detail[0].msg.replace(/^Value error,\s*/, "");
    }
  } catch {
    // Body was not JSON; fall through to the status-based message.
  }
  return `Request failed with status ${response.status}`;
}

async function createSession(): Promise<SessionCredentials> {
  const response = await withTimeout((signal) =>
    fetch(`${API_BASE_URL}/api/session`, { method: "POST", signal }),
  );

  if (!response.ok) {
    throw new ApiError(await readError(response), response.status);
  }

  const body = await response.json();
  const credentials: SessionCredentials = {
    sessionId: body.session_id,
    sessionKey: body.session_key,
  };
  storeSession(credentials);
  return credentials;
}

async function postChat(
  message: string,
  credentials: SessionCredentials,
): Promise<Response> {
  return withTimeout((signal) =>
    fetch(`${API_BASE_URL}/api/chat`, {
      method: "POST",
      signal,
      headers: {
        "Content-Type": "application/json",
        "X-Session-Id": credentials.sessionId,
        "X-Session-Key": credentials.sessionKey,
      },
      body: JSON.stringify({ message }),
    }),
  );
}

export async function sendChatMessage(message: string): Promise<ChatResult> {
  let credentials = loadSession() ?? (await createSession());
  let sessionRenewed = false;

  let response = await postChat(message, credentials);

  // The session lapsed or was evicted. Start a fresh one and retry exactly
  // once — a second 401 means something is genuinely wrong, and retrying
  // further would loop.
  if (response.status === 401) {
    clearSession();
    credentials = await createSession();
    sessionRenewed = true;
    response = await postChat(message, credentials);
  }

  if (!response.ok) {
    throw new ApiError(await readError(response), response.status);
  }

  const body = (await response.json()) as ChatResponse;
  return {
    answer: body.answer,
    sources: body.sources ?? [],
    grounded: Boolean(body.grounded),
    sessionRenewed,
  };
}
