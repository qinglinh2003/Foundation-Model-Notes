# Figure 25.5: Interface Failure Diagnostics

**Filename**: `fig_interface_failure_diagnostics.png`
**LaTeX label**: `fig:ch25-failure-diagnostics`
**Caption**: Interface failure diagnostics. Starting from confirmed encoding and alignment, the diagnostic flow checks whether the interface passes evidence and whether the LLM uses it. Failure types include projection bottleneck, query miss, prefix dilution, language-prior override, spatial loss, image-order confusion, training mismatch, and attention without causal use.

## Prompt

```text
Create a polished wide diagnostic flowchart for a graduate-level machine learning textbook.
Use the course's clean Zoom-inspired blue-white design system.
LANDSCAPE orientation, 16:9, spacious, readable, and visually precise.

CONCEPT:
After visual encoding (Ch23) and alignment (Ch24) have been confirmed, this figure guides the reader through diagnosing interface-level failures: did the interface pass visual evidence to the LLM, and did the LLM causally use it? The figure follows a single running error: the VLM answered "blue" even though the small cup is red.

OVERALL LAYOUT:
A left-to-right diagnostic pathway across four stages, with a 6% bottom strip. The stages occupy approximately 18%–28%–28%–20% of the canvas width, connected by thick (3 px) horizontal flow arrows (#2D8CFF) with rounded tips. 40 px outer margins. Each stage is vertically centered on the same horizontal midline.

═══ STAGE 1 (18%) — PRIOR STAGES CONFIRMED ═══

A vertical stack of two "confirmed" cards:

Card 1 (top): rounded rectangle (fill #E8F4FD, border #B7D9F2 1 px, corner radius 8 px, width 90% of stage).
  Left: a blue check circle (fill #2D8CFF, diameter 16 px, white ✓ inside).
  Right: "Encoding OK" in 10 pt semibold, and below it "cup evidence survives in V" in 8 pt #6B7280.

Card 2 (bottom, 6 px gap): same styling.
  Left: same blue check circle.
  Right: "Alignment OK" in 10 pt semibold, and below it "'red cup' matches region" in 8 pt #6B7280.

Between the two cards, to the left, place a tiny flat thumbnail (50 × 33 px) of the table scene with the small red cup visible. This anchors the running example without taking much space.

Below the cards, a small italic annotation: "Model still answers 'blue'" in 9 pt #D94A38 (muted red, to show this is the error under investigation).

═══ STAGE 2 (28%) — INTERFACE PASSES EVIDENCE? ═══

The central decision element. Draw a large diamond shape:
- Width ≈ 140 px, height ≈ 100 px
- Fill: #FFF5EB (pale warm)
- Border: #FF9F43, 2.5 px — THIS IS THE SINGLE ORANGE ACCENT
- Corner radius on diamond tips: 4 px (slightly softened points)
- Centered text in 11 pt bold #1A1A2E (split across 2–3 lines):
  "Did U carry"
  "the needed"
  "evidence?"

Below the diamond, a diagnostic tools panel:
A rounded rectangle (fill #F0F7FF, border #CFE3F7 1 px, corner radius 8 px) containing a vertical list of 4 diagnostic tools in 9 pt, each preceded by a small blue dot (●, 6 px, fill #2D8CFF):
  ● Caption oracle — give accurate caption; does answer fix?
  ● Crop through interface — crop cup region; re-run same VLM
  ● Token/query sweep — increase m or query count
  ● Trace audit — log token count, adapter type, resolution

Each tool description in 8 pt #6B7280, tool name in 9 pt semibold #1A1A2E. Keep the panel compact but readable — no more than 120 px tall.

═══ STAGE 3 (28%) — LLM USES EVIDENCE? ═══

A second decision diamond:
- Same size as Stage 2 diamond
- Fill: #E8F4FD (cool blue, not orange)
- Border: #2D8CFF, 1.5 px
- Text in 11 pt bold:
  "Did generation"
  "causally use"
  "image tokens?"

Below it, a diagnostic tools panel (same styling):
  ● Image-token ablation — remove visual tokens; answer unchanged?
  ● Conflict test — text says blue, image shows red; which wins?
  ● Multi-image order — swap image sequence; do references follow?
  ● Interface comparison — same encoder, different interface; failure changes?

═══ STAGE 4 (20%) — FAILURE MODE PANEL ═══

A tall rounded rectangle (fill white, border #CFE3F7 1.5 px, corner radius 10 px) containing 8 compact failure-mode tags arranged in two columns of 4:

LEFT COLUMN:
1. [narrow-waist icon] "Projection bottleneck"
2. [dashed-circle icon] "Query miss"
3. [fading-dots icon] "Prefix dilution"
4. [text-bubble icon] "Language-prior override"

RIGHT COLUMN:
5. [scrambled-grid icon] "Spatial loss"
6. [swapped 1↔2 icon] "Image-order confusion"
7. [broken-arrow icon] "Training mismatch"
8. [eye + ✗ icon] "Attention without use"

Each tag: a small rounded pill (fill #E8F4FD, border #CFE3F7, corner radius 10 px, height 28 px, width ~90 px). Icon on the left (12 × 12 px, single-color #2D8CFF line art), text on the right in 8 pt semibold #1A1A2E.

Icons should be simple symbolic glyphs:
- narrow waist: two vertical lines pinching together
- dashed circle: circle with dashed border (target missed)
- fading dots: three dots decreasing in opacity left to right
- text bubble: small speech bubble outline
- scrambled grid: 2 × 2 grid with arrows shuffling cells
- swapped 1↔2: "1" and "2" with a curved double-headed arrow
- broken arrow: arrow with a gap/break in the middle
- eye + ✗: eye outline with a small × overlaid

Title at top of panel: "Failure modes" in 10 pt semibold.

═══ FLOW CONNECTIONS ═══

Stage 1 → Stage 2: thick 3 px arrow, blue.
Stage 2 diamond → Stage 3 diamond: thick 3 px arrow, blue. From the right tip of diamond 2 to the left tip of diamond 3.
Stage 3 diamond → Stage 4 panel: thick 3 px arrow, blue. From the right tip of diamond 3 to the left edge of the failure panel.

From the bottom of each diamond, a thin 1 px dashed line (#CFE3F7) points down to the diagnostic tools panel below it, labeled "diagnose" in 8 pt #6B7280. These dashed lines should be short (just connecting diamond to panel).

═══ BOTTOM STRIP (6%) ═══

Full-width rounded rectangle (fill #F0F7FF, corner radius 8 px). Centered text in 11 pt semibold:
  "Attention to visual tokens is not proof of causal use — ablation and conflict tests are stronger diagnostics."

STYLE:
- Canvas: #FAFCFF
- Primary blue: #2D8CFF
- Light borders: #CFE3F7
- Pale fills: #E8F4FD, #D9EDFB, #F0F7FF
- Orange accent: #FF9F43 — ONLY on the Stage 2 diamond border
- Muted red: #D94A38 — ONLY for the "Model still answers 'blue'" annotation and the tiny cup in the thumbnail
- Text: #1A1A2E for labels/tags, #6B7280 for annotations/descriptions
- Font: clean sans-serif; semibold for diamond text/tool names/tag names, regular for descriptions
- Corners: 4–10 px rounded
- Stage number circles: small blue circles (fill #2D8CFF, 18 px diameter, white numeral) in the upper-left of each stage area, numbered 1–4
- Strokes: 1 px dashed lines, 1.5 px module/diamond borders (except orange diamond at 2.5 px), 3 px main flow arrows
- No gradients, no drop shadows, no 3D, no glow, no dark backgrounds

DO NOT:
- Repeat encoding/alignment diagnostic details from Ch23/Ch24 — Stage 1 just confirms they passed
- Use medical imagery, dashboards, or generic warning icons
- Use more than one orange element
- Place text smaller than 8 pt
- Let the diagnostic panels overlap with the flow arrows
- Make the figure poster-dense; keep tool lists compact and aligned
- Use photorealistic imagery or brand logos
- Add decorative elements that don't carry information
```

## Review Checklist

- [ ] Flow direction is clearly left to right across 4 numbered stages
- [ ] Stage 1 shows two "confirmed" cards with blue check marks + running example thumbnail
- [ ] "Model still answers 'blue'" error annotation is visible in muted red
- [ ] Stage 2 diamond is the single orange element; text asks about interface evidence
- [ ] Stage 3 diamond is blue; text asks about causal use
- [ ] Each diamond has a diagnostic tools panel below with 4 labeled tools
- [ ] Stage 4 shows 8 failure mode tags in two columns with distinct icons
- [ ] Bottom strip warns that attention ≠ causal proof
- [ ] Stage number circles (1–4) are present
- [ ] All text ≥ 8 pt; all tool names ≥ 9 pt
- [ ] No dark background, gradients, 3D, or extra accent colors
