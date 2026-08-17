import type { Source } from "@/lib/api";
import { SourceList } from "@/components/SourceList";

type ChatMessageProps = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  grounded?: boolean;
};

export function ChatMessage({
  role,
  content,
  sources = [],
  grounded = false,
}: ChatMessageProps) {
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

        {!isUser ? <GroundingBadge grounded={grounded} /> : null}
        {!isUser ? <SourceList sources={sources} /> : null}
      </div>
    </article>
  );
}

/**
 * Says where the answer came from.
 *
 * Without this, an uncited answer drawn from the model's general knowledge looks
 * identical to one quoted from a TRA document. Citations only exist for the
 * knowledge base, so the absence of them is information the reader needs.
 */
function GroundingBadge({ grounded }: { grounded: boolean }) {
  const label = grounded
    ? "Sourced from TRA documents"
    : "General information — not from TRA documents";

  return (
    <p
      style={{
        margin: "0.65rem 0 0",
        display: "inline-flex",
        alignItems: "center",
        gap: "0.4rem",
        padding: "0.2rem 0.55rem",
        borderRadius: 999,
        fontSize: "0.74rem",
        fontWeight: 600,
        letterSpacing: "0.02em",
        background: grounded ? "#e7efe8" : "#fbf1e3",
        color: grounded ? "var(--brand-deep)" : "#8a5a17",
        border: `1px solid ${grounded ? "#c6d8ca" : "#e8d3ae"}`,
      }}
    >
      <span aria-hidden="true">{grounded ? "◆" : "◇"}</span>
      {label}
    </p>
  );
}
