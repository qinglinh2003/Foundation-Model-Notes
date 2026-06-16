# Figure 25.2: Projection vs Query Bottleneck

**Filename**: `fig_projection_vs_query_bottleneck.png`
**LaTeX label**: `fig:ch25-projection-vs-query`
**Caption**: Projection versus query bottleneck. Left: a projector passes all $N_v$ patch tokens through a linear or MLP map into the LLM context, preserving token count but costing context budget. Right: a Q-Former uses $m \ll N_v$ learnable query tokens to extract compressed visual information, reducing context cost but risking detail loss.

## Prompt

```text
Create a polished wide side-by-side comparison diagram for a graduate-level machine learning textbook.
Use the course's clean Zoom-inspired blue-white design system.
LANDSCAPE orientation, 16:9, spacious, scan-friendly, and refined.

CONCEPT:
Compare two visual-language interface strategies: (A) a projector that passes all visual tokens into the LLM context, versus (B) a Q-Former that uses learned queries to compress them. The visual weight of the left column should feel "wide and token-heavy"; the right column should feel "selective and compressed." The reader should instantly see the token budget versus detail preservation tradeoff.

OVERALL LAYOUT:
Two equal columns (each 46% canvas width) separated by a 1 px vertical hairline (#CFE3F7) at the center. 40 px outer margins. A shared 6% bottom comparison strip spans both columns. Each column follows the same four-row rhythm from top to bottom: header → input grid → interface module → LLM context strip + tags.

─── LEFT COLUMN: PROJECTOR / VISUAL PREFIX ───

ROW 1 — HEADER:
A centered label in 13 pt semibold #1A1A2E:
  "Projector / Visual Prefix"
Below it, a thin 40% width horizontal rule (#CFE3F7, 1 px).

ROW 2 — INPUT GRID:
An 8 × 4 grid of small rounded squares (each 14 × 14 px, gap 3 px, fill #E8F4FD, border #CFE3F7 0.5 px). In the left two columns, rows 2–3, tint 2–3 squares with muted warm (#F2D9D5) to mark the red cup evidence. Label below: "N_v = 32 patch tokens" in 9 pt #6B7280.

ROW 3 — PROJECTOR MODULE:
A 2 px #2D8CFF arrow from the grid to a wide rounded-rectangle module (fill #D9EDFB, border #2D8CFF 1.5 px, corner radius 10 px, width ≈ 80% of column). Label centered: "Linear / MLP projector" in 11 pt semibold. The module should be visually wide to imply all tokens pass through.

Below the module, a 2 px arrow leads to a long horizontal row of 32 small capsule tokens (each ~10 × 16 px, fill #D9EDFB, border #B7D9F2, corner radius 8 px). The row should visually fill the column width and feel crowded/dense. In the left region of the row, tint 2–3 capsules with muted warm (#F2D9D5) to show cup evidence survives. Label above: "32 visual prefix tokens" in 9 pt.

ROW 4 — LLM CONTEXT STRIP:
A wide horizontal strip representing the LLM context window (fill white, border #CFE3F7 1 px, corner radius 6 px, height 28 px). Inside, show:
  [blue block ≈ 65% width labeled "visual prefix"] [gray block ≈ 25% labeled "text"] [tiny gray block ≈ 10% labeled "ans"]
The blue block should dominate the strip to visually communicate high context cost.

Below the strip, two small rounded pills side-by-side:
  ✓ pill (fill #E8F4FD, border #B7D9F2): "detail can survive" in 9 pt #2D8CFF
  ⚠ pill (fill white, border #CFE3F7): "high context cost" in 9 pt #6B7280

─── RIGHT COLUMN: Q-FORMER / QUERY BOTTLENECK ───

ROW 1 — HEADER:
Centered label: "Q-Former / Query Bottleneck" in 13 pt semibold.
Same thin rule below.

ROW 2 — INPUT + QUERIES:
Same 8 × 4 patch grid as the left column (identical layout, same warm-tinted cup squares). ABOVE the grid, place a row of 6 larger query capsules (each ~18 × 18 px, fill #B7D9F2, border #2D8CFF 1 px, corner radius 9 px) labeled: "6 learnable queries" in 9 pt. From each query capsule, draw 2–3 thin 0.75 px dashed lines (#2D8CFF, opacity 50%) reaching down to different regions of the patch grid — these are cross-attention lines. Crucially, make the lines from queries 4–6 miss the warm-tinted cup region, so the reader can see that some queries do not attend to the detail.

ROW 3 — Q-FORMER MODULE:
Arrow from queries into a rounded-rectangle module (fill #D9EDFB, border #2D8CFF 1.5 px, corner radius 10 px, width ≈ 50% of column — visually narrower than the left projector). Label: "Q-Former" in 11 pt semibold.

Below the module: a short arrow passes through a narrow orange bottleneck marker — this is the SINGLE ORANGE ACCENT. The bottleneck is a small hourglass shape or pinch point (fill #FFF0E0, border #FF9F43 2 px, width 20 px, height 24 px) placed on the arrow between the Q-Former output and the resulting tokens. It should be small but visually unmistakable.

Below the bottleneck: only 6 output capsules (each ~18 × 16 px, fill #D9EDFB, corner radius 8 px). Label: "m = 6 tokens" in 9 pt. The visual contrast with the left column's 32 tokens should be stark.

ROW 4 — LLM CONTEXT STRIP:
Same strip style as left, but:
  [blue block ≈ 20% labeled "visual"] [gray block ≈ 60% labeled "text"] [tiny gray block ≈ 20% labeled "ans"]
The blue block is much smaller — context is freed up.

Below, two pills:
  ✓ pill: "low context cost" in 9 pt #2D8CFF
  ⚠ pill: "may miss small details" in 9 pt #6B7280

─── BOTTOM COMPARISON STRIP (6%) ───

A full-width rounded rectangle (fill #F0F7FF, corner radius 8 px). Split into two cells aligned with the columns above:
  Left cell: "Preserves token count — spends context budget" in 10 pt semibold
  Right cell: "Saves context budget — selects evidence" in 10 pt semibold
Separate cells with a 1 px vertical hairline (#CFE3F7).

STYLE:
- Canvas: #FAFCFF
- Primary blue: #2D8CFF
- Light borders: #CFE3F7
- Pale fills: #E8F4FD, #D9EDFB, #B7D9F2
- Orange accent: #FF9F43 — ONLY on the right column's bottleneck hourglass
- Muted warm tint: #F2D9D5 — ONLY for cup-evidence squares/capsules
- Text: #1A1A2E headers, #6B7280 annotations
- Font: clean sans-serif, semibold for headers/module labels, regular for annotations
- Corners: 6–12 px rounded throughout
- Strokes: 0.5 px grid cell borders, 1 px hairlines/chip borders, 1.5 px module borders, 2 px arrows and orange bottleneck border
- Token capsule sizes must be consistent within each column; left tokens are smaller (crowded), right tokens slightly larger (spacious)
- No gradients, no drop shadows, no 3D, no glow, no dark backgrounds

DO NOT:
- Add cross-attention LLM layers; this figure only compares projector vs Q-Former compression
- Use more than one orange element
- Make the two columns asymmetric in height or vertical rhythm
- Show tiny illegible per-token labels; label groups
- Use photorealistic images or brand logos
- Place text smaller than 8 pt
- Fill empty space with decorative elements
```

## Review Checklist

- [ ] Left column: 32 patch tokens → projector → 32 prefix tokens → LLM strip dominated by visual tokens
- [ ] Right column: 32 patch tokens + 6 queries → Q-Former → orange bottleneck → 6 tokens → slim LLM strip
- [ ] Token count contrast is immediately obvious (32 vs 6)
- [ ] Cross-attention lines from queries to grid are visible; some miss the cup region
- [ ] Orange hourglass bottleneck is the only orange element
- [ ] Both columns share identical vertical rhythm (header, grid, module, strip)
- [ ] Benefit/risk pills present in both columns
- [ ] Bottom strip summarizes the tradeoff
- [ ] Warm-tinted cup evidence visible in both grids
- [ ] All text ≥ 8 pt; no clutter or decorative filler
