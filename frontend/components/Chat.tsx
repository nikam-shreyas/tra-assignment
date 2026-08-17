"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { ChatMessage } from "@/components/ChatMessage";
import { ApiError, clearSession, sendChatMessage, type Source } from "@/lib/api";

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  grounded?: boolean;
};

let messageCounter = 0;
function nextId(role: string): string {
  messageCounter += 1;
  return `${role}-${messageCounter}`;
}

export function Chat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || loading) {
      return;
    }

    setError(null);
    setNotice(null);
    setInput("");
    setMessages((prev) => [
      ...prev,
      { id: nextId("user"), role: "user", content: trimmed },
    ]);
    setLoading(true);

    try {
      const response = await sendChatMessage(trimmed);
      setMessages((prev) => [
        ...prev,
        {
          id: nextId("assistant"),
          role: "assistant",
          content: response.answer,
          sources: response.sources,
          grounded: response.grounded,
        },
      ]);
      if (response.sessionRenewed) {
        setNotice(
          "Your previous session had expired, so this message started a new conversation. Earlier replies are no longer remembered.",
        );
      }
    } catch (err) {
      setError(describeError(err));
    } finally {
      setLoading(false);
    }
  }

  function handleClear() {
    // Drop the server-side conversation too, otherwise the next message would
    // silently carry the history the user just asked to clear.
    clearSession();
    setMessages([]);
    setError(null);
    setNotice(null);
    setInput("");
  }

  const hasContent = messages.length > 0 || Boolean(error) || Boolean(notice);

  return (
    <section
      style={{
        background: "var(--panel)",
        border: "1px solid var(--border)",
        borderRadius: "var(--radius)",
        boxShadow: "var(--shadow)",
        overflow: "hidden",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "1rem",
          padding: "0.9rem 1.1rem",
          borderBottom: "1px solid var(--border)",
          background: "linear-gradient(90deg, #f7fbf8, #fff8ec)",
        }}
      >
        <div>
          <strong style={{ color: "var(--brand-deep)" }}>Conversation</strong>
          <p
            style={{
              margin: "0.15rem 0 0",
              color: "var(--ink-muted)",
              fontSize: "0.9rem",
            }}
          >
            Answers are grounded in TRA&rsquo;s knowledge base and cite the
            passages they draw from.
          </p>
        </div>
        <button
          type="button"
          onClick={handleClear}
          disabled={!hasContent}
          style={{
            border: "1px solid var(--border)",
            background: "#fff",
            borderRadius: 999,
            padding: "0.45rem 0.9rem",
            cursor: hasContent ? "pointer" : "not-allowed",
            color: "var(--ink)",
            opacity: hasContent ? 1 : 0.5,
          }}
        >
          Clear conversation
        </button>
      </div>

      <div
        style={{
          minHeight: 320,
          maxHeight: 480,
          overflowY: "auto",
          padding: "1.1rem",
          display: "flex",
          flexDirection: "column",
          gap: "0.85rem",
          background:
            "linear-gradient(180deg, rgba(247,251,248,0.65), rgba(255,252,246,0.9))",
        }}
      >
        {messages.length === 0 && !loading ? (
          <p style={{ margin: 0, color: "var(--ink-muted)" }}>
            Try asking: &ldquo;What is an IRS payment plan?&rdquo; or &ldquo;What
            documents might I need?&rdquo;
          </p>
        ) : null}

        {messages.map((message) => (
          <ChatMessage
            key={message.id}
            role={message.role}
            content={message.content}
            sources={message.sources}
            grounded={message.grounded}
          />
        ))}

        {loading ? (
          <p
            style={{ margin: 0, color: "var(--ink-muted)", fontStyle: "italic" }}
            role="status"
          >
            Thinking&hellip;
          </p>
        ) : null}

        <div ref={bottomRef} />
      </div>

      {notice ? (
        <Banner tone="notice" text={notice} />
      ) : null}
      {error ? <Banner tone="error" text={error} /> : null}

      <form
        onSubmit={handleSubmit}
        style={{
          display: "grid",
          gridTemplateColumns: "1fr auto",
          gap: "0.65rem",
          padding: "1rem 1.1rem 1.15rem",
          borderTop: "1px solid var(--border)",
        }}
      >
        <label htmlFor="chat-input" style={{ position: "absolute", left: -9999 }}>
          Message
        </label>
        <input
          id="chat-input"
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder="Ask a tax-resolution question…"
          disabled={loading}
          autoComplete="off"
          maxLength={2000}
          style={{
            width: "100%",
            border: "1px solid var(--border)",
            borderRadius: 12,
            padding: "0.8rem 0.95rem",
            background: "#fff",
            color: "var(--ink)",
          }}
        />
        <button
          type="submit"
          disabled={loading || input.trim().length === 0}
          style={{
            border: "none",
            borderRadius: 12,
            padding: "0.8rem 1.15rem",
            background: "var(--brand)",
            color: "#f7fffb",
            fontWeight: 600,
            cursor:
              loading || input.trim().length === 0 ? "not-allowed" : "pointer",
            opacity: loading || input.trim().length === 0 ? 0.6 : 1,
          }}
        >
          {loading ? "Sending…" : "Send"}
        </button>
      </form>
    </section>
  );
}

function Banner({ tone, text }: { tone: "error" | "notice"; text: string }) {
  const isError = tone === "error";
  return (
    <div
      role={isError ? "alert" : "status"}
      style={{
        margin: "0 1.1rem 0.75rem",
        padding: "0.75rem 0.9rem",
        borderRadius: 10,
        fontSize: "0.92rem",
        background: isError ? "var(--danger-bg)" : "#fbf1e3",
        color: isError ? "var(--danger)" : "#8a5a17",
        border: `1px solid ${isError ? "#f0c2c2" : "#e8d3ae"}`,
      }}
    >
      {text}
    </div>
  );
}

/** Turn a failure into something a person can act on. */
function describeError(err: unknown): string {
  if (err instanceof ApiError) {
    switch (err.status) {
      case 408:
        return err.message;
      case 429:
        return err.message; // turn cap or session rate limit; backend explains which
      case 503:
        return "The assistant is temporarily unavailable. Please try again in a moment.";
      default:
        return err.message;
    }
  }
  if (err instanceof TypeError) {
    // fetch() rejects with TypeError when it cannot reach the host at all.
    return "Could not reach the assistant. Check that the backend is running.";
  }
  return err instanceof Error ? err.message : "Something went wrong.";
}
