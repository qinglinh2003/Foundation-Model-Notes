# Figure 27.1: The Grounding Contract

**Filename**: `fig_grounding_contract.png`
**LaTeX label**: `fig:ch27-grounding-contract`
**Caption**: The grounding contract. A fluent answer is grounded only when each visual phrase can be traced to the right evidence: ``small cup'' to the target object, ``red'' to that object's attribute, and ``left of plate'' to the spatial relation in the image.

## Prompt

```text
Draw a grounding-contract diagram for a machine learning textbook. Use the
course's Zoom-inspired blue-white visual system. LANDSCAPE orientation, wide and
spacious. Match the visual language of Chapter 11 figures: rounded white cards,
thin blue borders, compact mini-visuals inside panels, sparse technical labels,
and one soft orange audit signal.

CONCEPT:
"A fluent visual answer is grounded only when each claim can be traced to the
right visible evidence." The figure should turn one answer sentence into a
claim-to-evidence audit.

MAIN COMPOSITION:
Use a three-part composition.

LEFT PANEL — IMAGE EVIDENCE:
Show a clean tabletop scene inside a rounded white card:
- muted red cup on the left;
- blue plate on the right/center;
- light table surface;
- a subtle dashed crop box around the cup.
Add three small evidence tags pointing into the image:
"object region", "attribute", "spatial relation".

CENTER PANEL — ANSWER AS CLAIMS:
Show the answer sentence in a large white card:
"The small red cup is left of the plate."
Break the sentence into four colored phrase chips underneath:
"small cup", "red", "left of", "plate".
Use primary blue for phrase chips. Use a tiny muted-red underline only under
"red".

RIGHT PANEL — GROUNDING CHECK:
Draw four audit rows, each with a check icon and a short label:
1. object exists
2. attribute belongs to target
3. relation is correct
4. counterfactual changes answer
Connect each phrase chip to the matching image evidence using thin blue lines.
Use soft orange (#FF9F43) only for a small "audit" badge and the counterfactual
row.

BOTTOM LESSON STRIP:
Add a concise strip:
"Grounding is a claim-to-evidence relationship."

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, border #CFE3F7, charcoal #1A1A2E,
steel gray #6B7280, and soft orange #FF9F43 only for the audit signal. Clean
technical textbook diagram. No dark background, no gradient, no decorative
blobs, no photorealism. Text must be sparse and readable.
```

## Review Checklist

- [ ] The red cup, blue plate, and left/right relation are visually clear.
- [ ] Each answer phrase maps to a specific visual evidence cue.
- [ ] The figure distinguishes fluency from grounding.
- [ ] Orange is reserved for the audit/counterfactual signal.
- [ ] The bottom lesson states grounding as claim-to-evidence.
