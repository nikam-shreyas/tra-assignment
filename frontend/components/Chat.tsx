"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { ChatMessage } from "@/components/ChatMessage";
import { SourceList } from "@/components/SourceList";
import { sendChatMessage, type Source } from "@/lib/api";

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
};

export function Chat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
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
    setInput("");
    const userMessage: Message = {
      id: `user-${Date.now()}`,
      role: "user",
      content: trimmed,
    };
    setMessages((prev) => [...prev, userMessage]);
    setLoading(true);

    try {
      const response = await sendChatMessage(trimmed);
      const assistantMessage: Message = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        content: response.answer,
        sources: response.sources ?? [],
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Something went wrong.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }

  function handleClear() {
    setMessages([]);
    setError(null);
    setInput("");
  }

  const latestSources =
    [...messages].reverse().find((m) => m.role === "assistant")?.sources ?? [];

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
          <p style={{ margin: "0.15rem 0 0", color: "var(--ink-muted)", fontSize: "0.9rem" }}>
            Backend currently returns a placeholder answer until AI is wired up.
          </p>
        </div>
        <button
          type="button"
          onClick={handleClear}
          disabled={messages.length === 0 && !error}
          style={{
            border: "1px solid var(--border)",
            background: "#fff",
            borderRadius: 999,
            padding: "0.45rem 0.9rem",
            cursor: messages.length === 0 && !error ? "not-allowed" : "pointer",
            color: "var(--ink)",
            opacity: messages.length === 0 && !error ? 0.5 : 1,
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
            Try asking: “What is an IRS payment plan?” or “What documents might
            I need?”
          </p>
        ) : null}

        {messages.map((message) => (
          <ChatMessage
            key={message.id}
            role={message.role}
            content={message.content}
            sources={message.sources}
          />
        ))}

        {loading ? (
          <p style={{ margin: 0, color: "var(--ink-muted)", fontStyle: "italic" }}>
            Thinking…
          </p>
        ) : null}

        <div ref={bottomRef} />
      </div>

      {error ? (
        <div
          role="alert"
          style={{
            margin: "0 1.1rem 0.75rem",
            padding: "0.75rem 0.9rem",
            borderRadius: 10,
            background: "var(--danger-bg)",
            color: "var(--danger)",
            border: "1px solid #f0c2c2",
          }}
        >
          {error}
        </div>
      ) : null}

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

      <div style={{ padding: "0 1.1rem 1.15rem" }}>
        <SourceList sources={latestSources} />
      </div>
    </section>
  );
}
