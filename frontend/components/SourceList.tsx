import type { Source } from "@/lib/api";

type SourceListProps = {
  sources: Source[];
};

/**
 * Citations for one assistant reply.
 *
 * The numbering matches the bracketed markers in the answer text: the backend
 * drops passages the model did not cite and renumbers what remains, so [n] here
 * always indexes this list.
 */
export function SourceList({ sources }: SourceListProps) {
  if (sources.length === 0) {
    return null;
  }

  return (
    <section
      aria-label="Sources"
      style={{
        marginTop: "0.85rem",
        paddingTop: "0.75rem",
        borderTop: "1px dashed var(--border)",
      }}
    >
      <h3
        style={{
          margin: "0 0 0.5rem",
          fontSize: "0.72rem",
          letterSpacing: "0.06em",
          textTransform: "uppercase",
          color: "var(--ink-muted)",
          fontWeight: 600,
        }}
      >
        Sources
      </h3>
      <ol
        style={{
          margin: 0,
          paddingLeft: "1.2rem",
          display: "flex",
          flexDirection: "column",
          gap: "0.5rem",
        }}
      >
        {sources.map((source) => (
          <li key={source.id} style={{ fontSize: "0.88rem", lineHeight: 1.45 }}>
            <span style={{ fontWeight: 600 }}>{source.title}</span>
            {source.heading && source.heading !== source.title ? (
              <span style={{ color: "var(--ink-muted)" }}> — {source.heading}</span>
            ) : null}
            {source.snippet ? (
              <p
                style={{
                  margin: "0.25rem 0 0",
                  color: "var(--ink-muted)",
                  fontSize: "0.84rem",
                }}
              >
                {source.snippet}
              </p>
            ) : null}
          </li>
        ))}
      </ol>
    </section>
  );
}
