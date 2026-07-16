# FinLens — Design.md

## 1. Scope of "Design" for this project
FinLens is API-first (Spring Boot gateway + Python ML service) — there is **no required end-user frontend** for MVP. "Design" here governs two things:
1. The optional minimal demo query UI (if built for the demo video)
2. The README/product-page visual language, since the README *is* the primary artifact recruiters will judge

## 2. If a demo query UI is built (optional, low priority)
- Keep it a single page: query box, answer panel, citation chips (filing name + page number, clickable/expandable)
- Theme: dark, technical/data-tool aesthetic — this is a finance/data product, not a consumer app
- Palette: near-black background (#0B0E14), off-white text (#E8EAED), single accent color for citations/highlights — a muted blue (#4C8DFF) or amber (#E0A526), not both
- Typography: monospace or semi-mono for numbers/citations (e.g. JetBrains Mono), a clean sans (Inter) for body text
- Show agent routing decision inline ("routed to: Table Agent") — this is a feature, not clutter; it demonstrates the architecture live during the demo

## 3. README / Product Page Visual Language
- Architecture diagram: draw.io or Excalidraw, NOT a wall of text — hand-drawn/sketch style Excalidraw diagrams read as more credible/less AI-generated than polished corporate diagrams for a portfolio project
- Eval results section: actual matplotlib graphs (bar chart: baseline vs hybrid retrieval scores) — never just a table of numbers alone
- Color-code sections consistently: green for "what works", amber for "known limitations" — signals maturity, not weakness
- Keep the README screenshot/GIF near the top — recruiters skim, the visual proof needs to be above the fold

## 4. Demo Video Guidance
- 3 minutes max. Structure: 20s problem statement → 60s live comparison query with citation trail on screen → 60s eval report walkthrough → 20s architecture recap
- Screen recording with voiceover, not silent — narrate the *why* behind the router agent decision live
