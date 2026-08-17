import type { Source } from "@/lib/api";

type SourceListProps = {
  sources: Source[];
};

export function SourceList({ sources }: SourceListProps) {
  if (sources.length === 0) {
    return null;
  }

  return (
    <section
      aria-label="Sources"
      style={{
        marginTop: "1rem",
        padding: "0.9rem 1rem",
        borderRadius: 12,
        border: "1px dashed var(--border)",
        background: "rgba(255,252,246,0.7)",
      }}
    >
      <h2
        style={{
          margin: "0 0 0.5rem",
          fontSize: "0.85rem",
          letterSpacing: "0.05em",
          textTransform: "uppercase",
          color: "var(--ink-muted)",
          fontWeight: 600,
        }}
      >
        Sources
      </h2>
      <ul style={{ margin: 0, paddingLeft: "1.15rem" }}>
        {sources.map((source) => (
          <li key={source.id} style={{ marginBottom: "0.25rem" }}>
            <span style={{ fontWeight: 600 }}>{source.title}</span>
            <span style={{ color: "var(--ink-muted)" }}> ({source.id})</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
