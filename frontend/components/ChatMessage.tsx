import type { Source } from "@/lib/api";

type ChatMessageProps = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
};

export function ChatMessage({ role, content, sources = [] }: ChatMessageProps) {
  const isUser = role === "user";

  return (
    <article
      style={{
        display: "flex",
        justifyContent: isUser ? "flex-end" : "flex-start",
      }}
    >
      <div
        style={{
          maxWidth: "85%",
          padding: "0.85rem 1rem",
          borderRadius: 14,
          background: isUser ? "var(--user-bubble)" : "var(--assistant-bubble)",
          color: isUser ? "#f7fffb" : "var(--ink)",
          border: isUser ? "none" : "1px solid var(--border)",
        }}
      >
        <p
          style={{
            margin: "0 0 0.35rem",
            fontSize: "0.75rem",
            letterSpacing: "0.04em",
            textTransform: "uppercase",
            opacity: 0.8,
          }}
        >
          {isUser ? "You" : "Assistant"}
        </p>
        <p style={{ margin: 0, whiteSpace: "pre-wrap", lineHeight: 1.5 }}>
          {content}
        </p>
        {!isUser && sources.length > 0 ? (
          <SourceListInline sources={sources} />
        ) : null}
      </div>
    </article>
  );
}

function SourceListInline({ sources }: { sources: Source[] }) {
  // Local import avoided to keep message rendering self-contained for now.
  // The shared SourceList component is used on the page for the latest reply.
  return (
    <ul
      style={{
        margin: "0.75rem 0 0",
        paddingLeft: "1.1rem",
        color: "var(--ink-muted)",
        fontSize: "0.9rem",
      }}
    >
      {sources.map((source) => (
        <li key={source.id}>{source.title}</li>
      ))}
    </ul>
  );
}
