# Figure 27.4: Visual Claim Audit Ladder

**Filename**: `fig_visual_claim_audit_ladder.png`
**LaTeX label**: `fig:ch27-visual-claim-audit-ladder`
**Caption**: Visual Claim Audit ladder. Start by extracting claims from an answer, then localize evidence, test counterfactual images, use crop oracles and distractors, run no-image and wrong-image controls, check human-visible evidence, and attribute the first broken layer.

## Prompt

```text
Draw a Visual Claim Audit ladder for a machine learning textbook. Use the
course's Zoom-inspired blue-white visual system. LANDSCAPE orientation, wide and
spacious. Match Chapter 11's technical diagram style: rounded cards, token/claim
strips, compact mini-visuals, and a single orange causal-test signal.

CONCEPT:
"A grounded answer should be sensitive to visual counterfactuals and insensitive
to irrelevant language priors." The figure should show an audit workflow, not a
generic flowchart.

MAIN COMPOSITION:
Use a rising staircase or ladder from left to right with eight compact steps.
Each step is a rounded white card with a tiny icon/mini-visual inside.

STEP 1 — EXTRACT CLAIMS:
Answer sentence split into claim chips:
"cup exists", "cup is red", "cup left of plate".

STEP 2 — LOCALIZE EVIDENCE:
Small image thumbnail with crop boxes around cup and plate.

STEP 3 — COUNTERFACTUAL IMAGE:
Two thumbnails: red cup -> blue cup. Use orange only on the changed attribute.

STEP 4 — CROP ORACLE:
Zoomed crop of the target cup passed to the model.

STEP 5 — DISTRACTOR TEST:
Add a second similar cup and ask whether reference still selects the target.

STEP 6 — NO-IMAGE / WRONG-IMAGE CONTROL:
Show an image slot crossed out and a mismatched image card.

STEP 7 — HUMAN-VISIBLE CHECK:
Tiny human-eye icon inspecting the same-resolution input.

STEP 8 — LAYER ATTRIBUTION:
Stack of labels: encoding, alignment, interface, data, binding, reasoning.
Highlight the first broken layer with a small orange marker.

BOTTOM LESSON STRIP:
"Prefer causal interventions over attention inspection."

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, border #CFE3F7, charcoal #1A1A2E,
steel gray #6B7280, and soft orange #FF9F43 only for counterfactual changes and
broken-layer markers. No dark background, no gradient, no decorative blobs, no
business-process icons. Keep labels short and readable.
```

## Review Checklist

- [ ] The workflow begins with claim extraction and ends with layer attribution.
- [ ] Counterfactual, crop, distractor, no-image, and wrong-image controls are visible.
- [ ] The figure communicates causal testing rather than attention-map trust.
- [ ] Orange marks interventions or the first broken layer only.
- [ ] The bottom lesson reinforces causal interventions.
