# Figure 26.1: From Architecture to Behavior

**Filename**: `fig_architecture_to_behavior.png`
**LaTeX label**: `fig:ch26-architecture-to-behavior`
**Caption**: From architecture to behavior. Visual tokens, alignment, and an interface make image evidence available to the LLM. Multimodal instruction data teaches what response behavior should be produced from that evidence: description, VQA, reference, explanation, refusal, or uncertainty.

## Prompt

```text
Draw a multimodal architecture-to-behavior diagram for a machine learning
textbook. Use the course's Zoom-inspired blue-white visual system. LANDSCAPE
orientation, wide and spacious. Match the visual richness of Chapter 11 figures:
rounded white cards with thin blue borders, compact technical mini-illustrations
inside each block, clear signal overlays, and one soft orange training signal.

CONCEPT:
"Architecture makes visual evidence available; data teaches what response
behavior is rewarded." The figure should show that visual tokens, alignment, and
an interface are necessary but not sufficient for assistant behavior. The
training examples define the response policy.

MAIN COMPOSITION:
Use a two-tier diagram.

TOP TIER — ARCHITECTURE PATH:
A left-to-right technical pipeline across the upper half:
Image -> Visual Tokens -> Alignment -> Interface -> LLM.
Each stage is a rounded white card with thin blue border (#CFE3F7), subtle
shadow, and a concrete mini-visual:
- Image: a small tabletop thumbnail with a muted red cup on the left, blue plate
  in the center, and a dashed crop box around the cup.
- Visual Tokens: a 6 by 4 token grid. Most tokens are pale blue; three cup tokens
  are lightly red-tinted.
- Alignment: paired word chips "red / cup / left" connected to matching token
  cells.
- Interface: a narrow bridge from visual-token dimension to LLM-readable blue
  capsules.
- LLM: a small transformer stack with three decoder layers.

BOTTOM TIER — DATA TEACHES BEHAVIOR:
Below the architecture path, draw a horizontal band of multimodal training
examples feeding upward into the LLM/output side. The band contains four compact
example cards:
- Caption: "a table setting"
- VQA: "Q: color? A: red"
- Instruction: "Answer in one sentence"
- Safety/uncertainty: "cannot determine"
Use soft orange (#FF9F43) only for this training-data band and its upward arrow,
labeled "behavior supervision."

RIGHT OUTPUT PANEL:
On the far right, place one large assistant output card titled "Assistant
behavior." Inside, show six short output modes as small blue rows:
Describe, Answer, Refer, Explain, Refuse, Uncertain.
Highlight one answer line: "The cup is red." Underline "red" in muted red.

KEY ANNOTATION:
At the bottom, add a concise lesson strip:
"Evidence flow is architectural; response behavior is trained."

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, light border #CFE3F7, charcoal
text #1A1A2E, steel gray #6B7280, and soft orange #FF9F43 for the behavior
supervision signal only. Clean technical textbook diagram, not a business slide.
No gradients, no dark background, no decorative blobs. Text must be short and
legible.
```

## Review Checklist

- [ ] The upper tier shows image evidence flowing through architecture into the LLM.
- [ ] The lower tier shows multimodal training examples as the behavior signal.
- [ ] Each architecture card contains a concrete mini-visual, not only text.
- [ ] Orange is reserved for behavior supervision.
- [ ] The red cup example appears in image, token, alignment, and answer form.
