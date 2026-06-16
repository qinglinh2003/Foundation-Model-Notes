# Figure 25.1: The Interface Problem

**Filename**: `fig_interface_problem.png`
**LaTeX label**: `fig:ch25-interface-problem`
**Caption**: The interface problem. A visual encoder produces features $V \in \mathbb{R}^{N_v \times d_v}$. The LLM expects tokens in $\mathbb{R}^{d_\text{LM}}$. The interface $g_\phi$ must bridge dimensions, compress or route tokens, decide where visual information enters the LLM, and be trained for compatibility.

## Prompt

```text
Create a polished wide technical illustration for a graduate-level machine learning textbook.
Use the course's clean Zoom-inspired blue-white design system.
LANDSCAPE orientation, 16:9, generous whitespace, high readability.

CONCEPT:
The visual-language interface is not a passive cable — it is a trainable communication channel that transforms visual encoder outputs into conditioning the LLM can use during generation. This figure teaches four bridge problems: dimension, token count, location, and training.

OVERALL LAYOUT:
Three horizontal zones occupy the full canvas width in a 28%–38%–28% split, with the central interface zone slightly taller and visually dominant. A thin 6% bottom strip spans the full width. All three zones sit on the same vertical midline, connected by wide horizontal flow arrows with softly rounded tips. Leave at least 24 px of breathing room between zones and 40 px margins on all sides.

ZONE A (LEFT 28%) — IMAGE + VISUAL ENCODER:
Top: a clean flat illustration of the running example — a pale wooden tabletop seen from slightly above. On the left sits a small red cup (muted red #D94A38, ~18% of the thumbnail area); center-right a round blue-rimmed plate; far right a tall clear glass. Use simple geometric shapes with flat fills — no photorealism, no drop shadow on the objects. The thumbnail has a 1 px #CFE3F7 border and 6 px rounded corners.

Below the thumbnail: a smooth 2 px arrow (#2D8CFF) curves downward into a rounded-rectangle module (fill #D9EDFB, border #2D8CFF 1.5 px, corner radius 10 px) labeled in 11 pt semibold:
  "Visual encoder  f_v"

Below the module: a neat 8-wide × 4-tall grid of small rounded squares (each 14 × 14 px, gap 3 px). Fill most squares with #E8F4FD. In the second column from the left, rows 2–3, fill 2–3 squares with a muted warm tint (#F2D9D5) to imply that cup evidence is spatially located inside V. Add a group label below the grid in 10 pt regular:
  "V ∈ ℝ^{N_v × d_v}"
and a tiny count annotation "N_v = 32 tokens" in 8 pt #6B7280 italic.

ZONE B (CENTER 38%) — INTERFACE BRIDGE:
This is the hero element. Draw a large bridge-shaped module:
- Wide input mouth on the left (≈ same height as the patch grid) tapers into a narrower internal waist, then flares slightly to a structured output on the right.
- Fill: a subtle linear tint from #FFF5EB (left edge) to #FFF0E0 (center) to #FFECD4 (right edge) — all within the warm-orange family but very pale, so the module reads as "orange-accented" without being loud.
- Border: 2 px #FF9F43 with 12 px corner radius.
- Internal waist line: a dashed vertical hairline (#FF9F43, 1 px) at the narrowest point, suggesting compression.
- Large centered label in 13 pt bold #1A1A2E:
  "Interface  g_φ"

Around the bridge, place four compact callout chips in a 2 × 2 grid (two above, two below the bridge). Each chip is a small rounded pill (fill #F0F7FF, border #CFE3F7, corner radius 16 px, height 26 px). Connect each to the bridge border with a thin 1 px #B7D9F2 leader line. Chip contents in 9 pt:

  TOP-LEFT chip:
    icon — two tiny vertical brackets of different heights
    text — "dimension  d_v → d_LM"

  TOP-RIGHT chip:
    icon — five small dots → two small dots (arrow between)
    text — "tokens  N_v → m"

  BOTTOM-LEFT chip:
    icon — three short horizontal lines with a caret marker at different positions
    text — "location  prefix / memory / interleave"

  BOTTOM-RIGHT chip:
    icon — a tiny gear with a circular arrow
    text — "training  adapter / partial / e2e"

Keep all icons as single-color (#2D8CFF) line drawings at 12 × 12 px. Do not use filled emoji or photorealistic icons.

ZONE C (RIGHT 28%) — LLM GENERATION:
Top: a short horizontal row of 6 polished capsule tokens (each ~40 × 18 px, fill #D9EDFB, border #B7D9F2, corner radius 9 px). Label the group above in 10 pt:
  "U ∈ ℝ^{m × d_LM}"
and a tiny count "m = 6" in 8 pt #6B7280 italic. This visually contrasts with the 32 tokens on the left.

Below the capsule row: a 2 px #2D8CFF arrow feeds into a large rounded-rectangle LLM module (fill #E8F4FD, border #2D8CFF, corner radius 10 px). Inside, stack three elements top-to-bottom:
  1. A small prompt card (fill white, 1 px #CFE3F7 border, corner radius 6 px) reading: "What color is the small cup?"
  2. A faint vertical ellipsis "⋮" to suggest layers of autoregressive generation.
  3. A small response card (fill white, same border) reading: "The cup is red."
     Under the word "red," place a 2 px underline in muted red (#D94A38) — no orange here.

Label the LLM module in 11 pt semibold centered above:
  "LLM decoder"

FLOW ARROWS:
- From the V grid to the interface bridge left mouth: a horizontal 2 px #2D8CFF arrow with a softly rounded tip.
- From the interface bridge right side to the U capsules: same style.
- From U capsules to LLM module: same style but shorter.
Make arrows horizontally aligned on the same y-center to keep the layout clean.

BOTTOM STRIP (6% HEIGHT):
A full-width rounded rectangle (fill #F0F7FF, border none, corner radius 8 px, 12 px vertical padding). Centered text in 11 pt semibold #1A1A2E:
  "The interface decides what visual evidence reaches generation."

STYLE:
- Canvas: #FAFCFF
- Primary blue: #2D8CFF
- Light borders: #CFE3F7
- Pale fills: #E8F4FD, #D9EDFB, #B7D9F2 (use as a stepped palette from lightest to deepest)
- Orange accent: #FF9F43 — ONLY on the interface bridge border and its internal dashed waist
- Muted red: #D94A38 — ONLY on the cup in the thumbnail, the warm-tint patch squares, and the "red" underline in the answer
- Text: #1A1A2E headers/labels, #6B7280 annotations/counts
- Font: clean sans-serif (Inter, Helvetica Neue, or similar); semibold for module labels, regular for annotations
- All corners rounded 6–12 px; no sharp rectangles
- No gradients except the very subtle warm tint inside the interface bridge
- No drop shadows, no glow, no 3D, no dark backgrounds
- Stroke widths: 1 px for leaders/chip borders, 1.5 px for module borders, 2 px for arrows and the interface bridge border
- Minimum text size: 8 pt (only for italic counts); all conceptual labels ≥ 10 pt

DO NOT:
- Make this look like CLIP retrieval or a similarity matrix
- Include brand logos or real product names
- Use more than one orange element system (the bridge)
- Add decorative elements that don't carry information
- Make the image thumbnail photorealistic
- Place text smaller than 8 pt anywhere
- Use dark fills or high-contrast neon colors
```

## Review Checklist

- [ ] Three zones clearly separated: image/encoder, interface bridge, LLM/generation
- [ ] Patch grid labeled V with N_v annotation; capsules labeled U with m annotation
- [ ] Token count contrast visible (32 vs 6)
- [ ] Interface bridge is the single orange focal element with visible compression waist
- [ ] Four callout chips present with distinct line-art icons
- [ ] Running example shows small red cup on left of tabletop
- [ ] LLM zone shows prompt → answer with "red" underlined in muted red
- [ ] Bottom strip states the interface lesson
- [ ] All text ≥ 8 pt; conceptual labels ≥ 10 pt
- [ ] No dark background, 3D, glow, logos, or extra accent colors
