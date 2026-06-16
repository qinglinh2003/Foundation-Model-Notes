# Figure 26.2: Data Types Teach Different Behaviors

**Filename**: `fig_data_types_behaviors.png`
**LaTeX label**: `fig:ch26-data-types-behaviors`
**Caption**: Data types teach different behaviors. Short captions, detailed captions, VQA, instruction data, grounding, symbolic visual data, reasoning targets, hard negatives, and safety data each reward a different response policy. Missing data types create predictable failure modes.

## Prompt

```text
Draw a data-type taxonomy diagram for a machine learning textbook. Use the
course's Zoom-inspired blue-white visual system. LANDSCAPE orientation, wide and
spacious. Match Chapter 11's taxonomy and template figures: structured rows,
compact internal examples, clean role labels, and a clear mapping from training
format to supervised behavior.

CONCEPT:
"The same image can define different target behaviors." A caption, a VQA pair,
a grounding example, and a refusal example may share the same visual evidence,
but they reward different response policies.

MAIN COMPOSITION:
Use a left-to-right "same image -> data formats -> learned behaviors" layout.

LEFT ANCHOR — SAME IMAGE:
Place one large white image card on the left with the running example: a small
muted red cup on the left of a blue plate on a pale table. Below it, show a tiny
visual-token strip labeled "same visual evidence." A thin blue arrow leads from
this card to the taxonomy.

CENTER — DATA FORMAT TAXONOMY:
Create a vertical stack of seven rounded white rows with thin blue borders.
Each row has three mini-columns:
1. Data type label
2. Target example
3. What behavior it trains

Rows:
- Short caption | "a table setting" | broad description
- Detailed caption | "small red cup on the left" | attributes + relations
- VQA | "Q: color? A: red" | question-conditioned answers
- Grounding / referring | phrase + small box icon | local reference
- OCR / chart / document | text patch + answer | symbolic visual reading
- Hard negatives | red cup vs blue cup pair | discrimination
- Safety / uncertainty | "cannot determine" | boundaries

Use tiny blue line icons in the first column, but keep the rows readable. Do not
make this look like a spreadsheet; use generous row height and internal
mini-visuals like Ch11 source taxonomy and chat-template figures.

RIGHT SIDE — FAILURE IF MISSING:
On the right, draw a pale-blue side panel titled "If missing..." with four short
failure chips:
"ignores details", "guesses from text", "weak reference", "overconfident."
Connect representative rows to failure chips with faint blue hairlines.

ORANGE ACCENT:
Use soft orange (#FF9F43) only for a small badge above the center stack labeled
"target response = supervision." This is the single conceptual highlight.

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, border #CFE3F7, charcoal #1A1A2E,
steel gray #6B7280, and soft orange #FF9F43 for one accent only. Clean technical
textbook diagram; no dark background, no gradient, no decorative blobs. Text
must be sparse and legible at textbook width.
```

## Review Checklist

- [ ] The same image is visibly reused across different data formats.
- [ ] Each row has data type, target example, and trained behavior.
- [ ] Hard negatives are included as a distinct training signal.
- [ ] Failure chips show predictable gaps when data types are missing.
- [ ] Orange is used only for the supervision badge.
