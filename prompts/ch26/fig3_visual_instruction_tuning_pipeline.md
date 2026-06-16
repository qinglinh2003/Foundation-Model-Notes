# Figure 26.3: Visual Instruction Tuning Pipeline

**Filename**: `fig_visual_instruction_tuning_pipeline.png`
**LaTeX label**: `fig:ch26-visual-instruction-tuning-pipeline`
**Caption**: Visual instruction tuning pipeline. Image-conditioned examples are wrapped in a chat template, the model is conditioned on image and user turns, and the training loss is usually applied to assistant response tokens. The target response teaches the behavior, not just the visual content.

## Prompt

```text
Draw a visual-instruction-tuning pipeline for a machine learning textbook. Use
the course's Zoom-inspired blue-white visual system. LANDSCAPE orientation, wide
and spacious. Match Chapter 11 "Chat Template Anatomy" and "Sequence Packing":
token-level detail, role-colored spans, loss-mask overlays, and compact
technical labels.

CONCEPT:
"Multimodal SFT is still next-token training, but the conditioning context now
includes an image." The figure should show that the image and user message are
context, while assistant response tokens are the supervised behavior.

MAIN COMPOSITION:
Use a three-tier technical diagram.

TOP TIER — HUMAN-READABLE MULTIMODAL EXAMPLE:
Three stacked cards:
1. Image card: tabletop scene with the small red cup.
2. User card: "What color is the cup?"
3. Assistant target card: "The cup is red."
Use small role badges: image, user, assistant.

MIDDLE TIER — SERIALIZED MULTIMODAL CHAT TEMPLATE:
Flatten the same example into one long horizontal token strip:
<image> <|user|> What color is the cup? <|assistant|> The cup is red. <eos>
Represent:
- image tokens as pale blue square blocks with a tiny cup-token highlight
- role delimiters as small charcoal badges
- user tokens as pale blue word blocks
- assistant tokens as primary blue word blocks
- eos as a small stop badge
Draw faint vertical guide lines connecting each top card to its span in the
serialized strip.

BOTTOM TIER — LOSS MASK OVERLAY:
Align a second thin strip below the serialized sequence. Image and user spans
are muted and labeled "context only." Assistant answer tokens glow in soft
orange (#FF9F43) and are labeled "loss = 1." Add a compact equation card:
L_SFT = - sum m_t log p(x_t | x_<t), with m_t = 1 on assistant tokens.

SIDE CALLOUTS:
Add three small callout cards pointing to the template:
- "Image tokens condition generation"
- "User turn is context"
- "Assistant span is supervised"

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, light border #CFE3F7, charcoal
#1A1A2E, steel gray #6B7280, and soft orange #FF9F43 only for supervised
assistant tokens. Clean technical textbook diagram; no dark background, no
gradient, no decorative icons. Keep all text legible.
```

## Review Checklist

- [ ] Human-readable image/user/assistant cards map to the serialized token strip.
- [ ] Role delimiters and image tokens are visible but not over-dominant.
- [ ] Only assistant response tokens have loss = 1.
- [ ] The red cup answer is supervised, while image and user tokens are context.
- [ ] The equation card is compact and readable.
