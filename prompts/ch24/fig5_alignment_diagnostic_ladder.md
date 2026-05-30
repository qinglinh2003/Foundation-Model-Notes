# Figure 24.5: Alignment Diagnostic Ladder

**Filename**: `fig_alignment_diagnostic_ladder.png`
**LaTeX label**: `fig:ch24-alignment-diagnostic-ladder`
**Caption**: A diagnostic ladder for cross-modal alignment. Start with broad retrieval and zero-shot tests, then move to hard negatives, crop oracles, cross-encoder checks, visual probes, and language-only controls.

## Prompt

```text
Draw a wide diagnostic ladder diagram for a graduate-level machine learning textbook.
Use the course's Zoom-inspired blue-white visual system.
LANDSCAPE orientation, wide and spacious.

CONCEPT:
Show a practical audit ladder for deciding whether a multimodal error is an encoding failure, alignment failure, interface failure, or benchmark artifact.

MAIN COMPOSITION:
Create a left-to-right ascending ladder with nine numbered rungs. Each rung should have a compact icon, short label, and one-line diagnostic question. Use connected blue steps or tiles.

RUNG 1 -- RETRIEVAL:
Icon: image and caption cards. Text: "Can image and caption find each other?"

RUNG 2 -- ZERO-SHOT:
Icon: prompt list with score bars. Text: "Does the right class prompt win?"

RUNG 3 -- ATTRIBUTE SWAP:
Icon: red/blue cup-plate mini-cards. Text: "Does red bind to the right object?"

RUNG 4 -- RELATION SWAP:
Icon: left/right arrows between cup and plate. Text: "Does left/right change the score?"

RUNG 5 -- COMPOSITION:
Icon: same word tiles rearranged. Text: "Do word order and structure matter?"

RUNG 6 -- CROP ORACLE:
Icon: crop window around a small cup. Text: "Does local crop fix matching?"

RUNG 7 -- CROSS-ENCODER CHECK:
Icon: image and text entering one fusion block. Text: "Does joint processing succeed?"

RUNG 8 -- VISUAL PROBE:
Icon: probe needle reading feature bars. Text: "Do visual features contain the fact?"

RUNG 9 -- LANGUAGE-ONLY CONTROL:
Icon: image crossed out, text-only card. Text: "Can a blind baseline solve it?"

RIGHT SIDE -- ATTRIBUTION OUTPUT:
Add a vertical output panel titled "Likely bottleneck" with four labeled chips:
"encoding", "alignment", "interface", "benchmark bias".
Use the single orange accent only on the "alignment" chip.

BOTTOM STRIP:
Add a summary banner:
"Move from broad success to controlled negatives before blaming reasoning."

STYLE:
- Background: #FAFCFF
- Primary blue: #2D8CFF
- Light border: #CFE3F7
- Pale fills: stepped blues #B7D9F2, #D9EDFB, #E8F4FD
- Orange accent: #FF9F43 — use only on the "alignment" bottleneck chip
- Text: #1A1A2E for headers, #6B7280 for annotations
- Clean sans-serif typography
- No gradients, no dark background, no 3D, no glow

IMPORTANT:
- Keep each rung compact but visually distinct.
- Use all nine diagnostics in order.
- Do not overload the figure with paragraphs; each rung gets one short question.
- Include the four bottleneck categories on the right.
- Use exactly one orange focal element: the alignment chip.
- All labels must be readable at 50% PDF width.
- Fill the full width with the ladder and output panel.
- Do not use product logos, screenshots, or photorealistic images.
```

## Review Checklist

- [ ] Nine rungs appear in the correct order
- [ ] Each rung has an icon, label, and short diagnostic question
- [ ] Crop oracle, cross-encoder check, visual probe, and language-only control are included
- [ ] Right-side output panel lists encoding, alignment, interface, and benchmark bias
- [ ] Only the alignment chip uses orange
- [ ] Bottom strip says to use controlled negatives before blaming reasoning
- [ ] Text remains readable at 50% PDF width
- [ ] No logos, screenshots, dark background, gradients, 3D, or empty regions
