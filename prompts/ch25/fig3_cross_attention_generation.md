# Figure 25.3: Cross-Attention During Generation

**Filename**: `fig_cross_attention_generation.png`
**LaTeX label**: `fig:ch25-cross-attention`
**Caption**: Cross-attention during generation. At selected Transformer layers, the LLM's hidden states cross-attend to visual features stored as a visual memory. The gating scalar $\alpha$ controls how much visual conditioning enters each layer.

## Prompt

```text
Create a polished wide architecture diagram for a graduate-level machine learning textbook.
Use the course's clean Zoom-inspired blue-white design system.
LANDSCAPE orientation, 16:9, generous whitespace, high readability.

CONCEPT:
Cross-attention turns visual evidence from a prefix into a persistent memory that the LLM queries during generation. This figure must visually distinguish: (1) text self-attention (within the LLM layers) from (2) cross-attention to an external visual memory bank. The key insight is that visual evidence is not consumed once as a prefix but can be queried at multiple layers during generation.

OVERALL LAYOUT:
Three vertical zones in a 22%–50%–22% split, with 40 px margins and a 6% bottom strip. The center zone (the LLM layer stack) is the tallest element and anchors the composition. The left zone (visual memory) and right zone (generation output) are vertically centered relative to the stack.

═══ LEFT ZONE (22%) — VISUAL MEMORY BANK ═══

Top: a small flat thumbnail (same running example: wooden tabletop, small red cup left, plate center-right, glass far right). Thumbnail size ≈ 100 × 65 px, 1 px #CFE3F7 border, 6 px corners. Below it a thin arrow into a compact rounded module: "Encoder + Resampler" (fill #D9EDFB, border #2D8CFF 1.5 px, 10 px corners, 11 pt semibold label).

Below the module: a tall vertical card representing the visual memory bank. Design it as a clean "memory column":
- Outer shell: rounded rectangle, fill white, border #2D8CFF 1.5 px, corner radius 10 px, height ≈ 60% of the center stack height.
- Inside: 12 horizontal memory slots stacked vertically with 2 px gaps. Each slot is a slim rounded rectangle (fill #E8F4FD, height 12 px, corner radius 4 px).
- Slot 3 from the top: fill with muted warm tint (#F2D9D5) to imply the cup evidence occupies this memory position.
- Label centered below the card: "Visual memory V'" in 10 pt semibold.
- Small count: "12 slots" in 8 pt #6B7280 italic.

The memory card should look like a stable, always-available data structure — clean, vertical, and orderly.

═══ CENTER ZONE (50%) — LLM LAYER STACK ═══

Draw a vertical stack of exactly 4 Transformer layer blocks, bottom to top, with 8 px vertical gaps between them. Each block is a wide rounded rectangle (fill #E8F4FD, border #CFE3F7 1 px, corner radius 8 px, width ≈ 85% of the center zone, height ≈ 60 px). Label each in the upper-left corner: "Layer 1", "Layer 2", "Layer 3", "Layer 4" in 9 pt #6B7280.

Inside each layer block, show a short horizontal strip of 8 small text-token squares (fill #D9EDFB, 10 × 10 px, 2 px gaps) representing hidden states. Above them a small curved self-attention arc labeled "self-attn" in 8 pt.

CROSS-ATTENTION AT LAYERS 2 AND 4:
At Layer 2 and Layer 4 only, attach a side module on the left edge of the layer block:
- A small rounded rectangle (fill #FFF5EB, border #FF9F43 1.5 px, corner radius 6 px, width 70 px, height 24 px) labeled "×-attn" in 9 pt bold.
- Inside or beside this module, a small orange circle (fill #FF9F43, diameter 14 px) with a white "α" letter — this is the gate.
- From the ×-attn module, draw a clean 1.5 px arrow (#2D8CFF, not orange) pointing LEFT to the visual memory bank, with a small arrowhead touching the memory card.
- A return arrow (1.5 px, #2D8CFF) comes back from the memory bank into the ×-attn module, then merges back into the layer's hidden states via a small "+" merge circle.

The arrows should be gently curved to avoid overlap. Route the Layer 2 arrows to the upper half of the memory bank; Layer 4 arrows to the lower half. This creates a clean "query and return" visual.

LAYERS 1 AND 3:
No cross-attention module. These layers only show self-attention. This contrast reinforces that cross-attention is selective, not at every layer.

Below the stack (bottom of center zone), place a prompt card:
  A small rounded card (fill white, border #CFE3F7 1 px, corner radius 6 px) reading: "What color is the small cup?" in 10 pt. A 2 px arrow points upward into Layer 1.

Above the stack (top of center zone): a next-token output zone with an arrow pointing right into the right zone.

═══ RIGHT ZONE (22%) — GENERATION OUTPUT ═══

A vertical strip of generated token capsules, top to bottom:
  "The"  "cup"  "is"  "red"  "."
Each capsule: 50 × 22 px, fill #D9EDFB, border #B7D9F2, corner radius 8 px, 10 pt text centered.
The "red" capsule has a 2 px underline in muted red (#D94A38).

To the left of "red", draw a thin 0.75 px dashed trace line (#D94A38, opacity 40%) looping back toward the Layer 4 cross-attention module, to suggest the answer depended on visual evidence retrieved at that layer. This line should be subtle — a visual hint, not a heavy connection.

A small annotation near the output: "generation conditioned on visual memory" in 8 pt #6B7280 italic.

═══ BOTTOM STRIP (6%) ═══

Full-width rounded rectangle (fill #F0F7FF, corner radius 8 px). Centered text in 11 pt semibold:
  "Visual evidence becomes a memory the language model queries during generation."

═══ ORANGE ACCENT RULE ═══
Orange (#FF9F43) appears ONLY on:
- The ×-attn module borders at Layers 2 and 4
- The α gate circles at Layers 2 and 4
These form a single repeated orange mechanism (gated cross-attention). Everything else is blue-white. The cross-attention arrows themselves are blue, not orange.

STYLE:
- Canvas: #FAFCFF
- Primary blue: #2D8CFF
- Light borders: #CFE3F7
- Pale fills: #E8F4FD, #D9EDFB, #B7D9F2
- Orange accent: #FF9F43 — only ×-attn modules and α gates
- Muted red: #D94A38 — only cup memory slot, "red" underline, and faint trace line
- Text: #1A1A2E for labels, #6B7280 for annotations
- Font: clean sans-serif; semibold for zone/module labels, regular for annotations
- Corners: 4–10 px rounded
- Strokes: 0.75 px dashed traces, 1 px layer borders, 1.5 px module borders and cross-attention arrows, 2 px main flow arrows
- No gradients, no drop shadows, no 3D, no glow, no dark backgrounds

DO NOT:
- Show visual tokens as a prompt prefix inserted into the text sequence
- Draw all 4 layers with cross-attention — only Layers 2 and 4
- Imply attention proves causal use (the figure shows the mechanism, not a claim about effectiveness)
- Make the Transformer stack a detailed implementation diagram with FFN/norm sublayers
- Use more than one orange accent system
- Include brand logos or model names
- Place text smaller than 8 pt
- Let arrows cross over each other; route them cleanly with gentle curves
```

## Review Checklist

- [ ] Visual memory bank is a vertical card with 12 slots, separate from the LLM context
- [ ] LLM layer stack has exactly 4 layers; only Layers 2 and 4 have cross-attention
- [ ] Cross-attention arrows clearly query the memory bank and return evidence
- [ ] α gates are orange circles at Layers 2 and 4
- [ ] Layers 1 and 3 show only self-attention (no ×-attn)
- [ ] Prompt card shows "What color is the small cup?"
- [ ] Generated output includes "red" with muted red underline
- [ ] Faint trace line from "red" back to Layer 4 cross-attention
- [ ] Memory bank includes one warm-tinted slot for cup evidence
- [ ] Bottom strip states the memory/query lesson
- [ ] No visual prefix pattern shown — this is cross-attention, not prefix
- [ ] All text ≥ 8 pt; no clutter
