import { Chat } from "@/components/Chat";

export default function HomePage() {
  return (
    <main
      style={{
        maxWidth: 880,
        margin: "0 auto",
        padding: "2.5rem 1.25rem 3rem",
      }}
    >
      <header style={{ marginBottom: "1.75rem" }}>
        <p
          style={{
            margin: 0,
            fontFamily: "var(--font-display-loaded), var(--font-display)",
            color: "var(--brand)",
            fontWeight: 600,
            letterSpacing: "0.02em",
          }}
        >
          Tax Relief Advocates
        </p>
        <h1
          style={{
            margin: "0.35rem 0 0.75rem",
            fontFamily: "var(--font-display-loaded), var(--font-display)",
            fontSize: "clamp(2rem, 4vw, 2.75rem)",
            lineHeight: 1.15,
            color: "var(--brand-deep)",
          }}
        >
          Tax Resolution Assistant
        </h1>
        <p
          style={{
            margin: 0,
            maxWidth: "62ch",
            color: "var(--ink-muted)",
            fontSize: "1.05rem",
            lineHeight: 1.55,
          }}
        >
          Ask questions about payment plans, offers in compromise, collections,
          and documents. This is an informational demo assistant—not a
          substitute for professional tax or legal advice.
        </p>
      </header>

      <Chat />
    </main>
  );
}
