# Figure 25.4: Four Interface Patterns

**Filename**: `fig_four_interface_patterns.png`
**LaTeX label**: `fig:ch25-four-patterns`
**Caption**: Four interface patterns. From left to right: projector-based visual prefix, Q-Former query bottleneck, cross-attention to visual memory, and interleaved multimodal tokens. Each pattern makes different tradeoffs in token budget, visual detail preservation, LLM modification, and engineering complexity.

## Prompt

```text
Create a polished wide four-column comparison chart for a graduate-level machine learning textbook.
Use the course's clean Zoom-inspired blue-white design system.
LANDSCAPE orientation, 16:9, spacious, scan-friendly, and visually refined.

CONCEPT:
Summarize the four main visual-language interface patterns in one figure. The reader should see, for each pattern: a compact architectural sketch, what enters the LLM, and the main benefit/risk tradeoff. This is a reference figure — it should be visually crisp, balanced, and easy to return to.

OVERALL LAYOUT:
An 8% top banner, four equal columns (each ~23% canvas width), and a 6% bottom strip. Columns are separated by 1 px vertical hairlines (#CFE3F7). 40 px outer margins. All four columns share identical internal vertical rhythm:
  Row A: pattern title (fixed height)
  Row B: architectural mini-diagram (50% of column height — the visual core)
  Row C: "what enters LLM" one-line label
  Row D: benefit pill + risk pill

─── TOP BANNER (8%) ───

A single full-width rounded rectangle (fill #FFF5EB, border #FF9F43 1.5 px, corner radius 8 px). Centered text in 12 pt bold #1A1A2E:
  "Same question: how does visual evidence enter generation?"
This is the ONLY orange element in the entire figure.

─── COLUMN 1: PROJECTOR / PREFIX ───

ROW A — Title: "Projector / Prefix" in 12 pt semibold #1A1A2E, centered. Below, a thin 50% width rule (#CFE3F7).

ROW B — Mini-diagram (top to bottom within the cell):
1. A small 4 × 3 grid of pale blue squares (patch tokens, fill #E8F4FD, 8 × 8 px, gap 2 px).
2. A downward arrow (1.5 px #2D8CFF) into a small rounded module labeled "MLP" (fill #D9EDFB, border #2D8CFF 1 px, 6 px corners, 9 pt label).
3. A downward arrow into a wide horizontal strip — the LLM context. Inside the strip, show a LONG blue segment labeled "vis" (≈ 65% of strip) followed by a short gray segment labeled "text" (≈ 35%). The blue segment is filled with tiny vertical tick marks to suggest many tokens. The strip has fill white, border #CFE3F7, corner radius 4 px, height 20 px.

ROW C — "What enters LLM" label in 9 pt #6B7280:
  "All N_v tokens as soft prompt prefix"

ROW D — Two stacked pills, centered:
  ✓ pill (fill #E8F4FD, border #B7D9F2, corner radius 12 px, height 22 px): "simple + modular" in 9 pt #2D8CFF
  ⚠ pill (fill white, border #CFE3F7, corner radius 12 px, height 22 px): "context cost / prefix ignored" in 9 pt #6B7280
  4 px gap between pills.

─── COLUMN 2: Q-FORMER / QUERY ───

ROW A — Title: "Q-Former / Query" in 12 pt semibold.

ROW B — Mini-diagram:
1. Same 4 × 3 patch grid.
2. Above the grid, 4 small darker blue circles (fill #B7D9F2, border #2D8CFF, 8 × 8 px) — learnable query tokens. Draw 2–3 thin dashed lines (0.75 px #2D8CFF, opacity 50%) from queries to selected grid squares.
3. Arrow through a small module labeled "Q-F" (same styling as Column 1's MLP).
4. Arrow into a narrow LLM context strip. Inside: a SHORT blue segment labeled "vis" (≈ 20%) + long gray segment labeled "text" (≈ 80%). The blue segment is thin — few tokens.

ROW C — "m ≪ N_v compressed tokens"

ROW D — Pills:
  ✓ "token efficient"
  ⚠ "query may miss evidence"

─── COLUMN 3: CROSS-ATTENTION ───

ROW A — Title: "Cross-Attention" in 12 pt semibold.

ROW B — Mini-diagram:
1. On the left side of the cell: a small vertical memory card (fill white, border #2D8CFF 1 px, corner radius 4 px) with 5 horizontal slot lines inside. Label beside: "V'" in 8 pt.
2. On the right side: a vertical stack of 3 small rounded layer blocks (fill #E8F4FD, border #CFE3F7, 8 × 20 px). The middle layer block has a small side tab labeled "×" that connects via a thin horizontal arrow to the memory card.
3. Above the stack: a small text output area with "ans" in 8 pt.
The key visual: the memory is BESIDE the LLM, not inside the context strip. No context strip in this column — the visual tokens don't enter the prompt.

ROW C — "Visual features queried via attention layers"

ROW D — Pills:
  ✓ "persistent visual access"
  ⚠ "requires LLM modification"

─── COLUMN 4: INTERLEAVED TOKENS ───

ROW A — Title: "Interleaved Tokens" in 12 pt semibold.

ROW B — Mini-diagram:
1. A single long horizontal sequence strip (fill white, border #CFE3F7, corner radius 4 px, height 20 px) running the full column width.
2. Inside: alternating segments:
   [gray "text"] [blue "img₁"] [gray "text"] [blue "img₂"] [gray "text"]
   Use subscript numbers to show image identity/ordering.
3. Below the strip, small tag: "unified sequence" in 8 pt #6B7280.
4. Below that: a small multi-row token grid showing the strip feeding into a single LLM block, emphasizing that everything is one sequence.

ROW C — "Images and text share one context window"

ROW D — Pills:
  ✓ "unified context"
  ⚠ "budget + ordering pressure"

─── BOTTOM STRIP (6%) ───

Full-width rounded rectangle (fill #F0F7FF, corner radius 8 px). Four cells aligned with columns above, each containing the pattern's one-word design ethos in 10 pt semibold:
  "Simplicity"  |  "Compression"  |  "Persistence"  |  "Unification"
Cells separated by 1 px vertical hairlines.

STYLE:
- Canvas: #FAFCFF
- Primary blue: #2D8CFF
- Light borders: #CFE3F7
- Pale fills: #E8F4FD, #D9EDFB, #B7D9F2
- Orange accent: #FF9F43 — ONLY on the top question banner border
- Text: #1A1A2E headers, #6B7280 annotations
- Font: clean sans-serif; semibold for titles/labels, regular for descriptions
- Corners: 4–12 px rounded
- Benefit pills: fill #E8F4FD, text #2D8CFF
- Risk pills: fill white, border #CFE3F7, text #6B7280
- All mini-diagrams use the SAME design language: same square size for patch tokens, same module styling, same arrow weight (1.5 px)
- No gradients, no drop shadows, no 3D, no glow, no dark backgrounds

DO NOT:
- Turn this into a model survey with product names (no "BLIP-2", "LLaVA", "Flamingo" labels)
- Use more than one orange element
- Make columns uneven in height or internal rhythm
- Add excessive detail to mini-diagrams — they should be schematic, not architectural blueprints
- Place text smaller than 8 pt
- Use photorealistic imagery or brand logos
- Add decorative elements that don't carry information
```

## Review Checklist

- [ ] Four columns with identical vertical rhythm: title, mini-diagram, "what enters LLM", pills
- [ ] Each mini-diagram is visually distinct but uses consistent design language
- [ ] Column 1 shows many tokens filling the context strip
- [ ] Column 2 shows few tokens after compression
- [ ] Column 3 shows memory beside the LLM, not in the context
- [ ] Column 4 shows interleaved image/text segments with image-ID subscripts
- [ ] Top orange banner is the only orange element
- [ ] Bottom strip has four one-word design ethos labels
- [ ] No model/product names appear
- [ ] All text ≥ 8 pt; pills readable at 50% PDF width
