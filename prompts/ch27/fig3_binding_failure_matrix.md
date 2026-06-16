# Figure 27.3: Binding Failure Matrix

**Filename**: `fig_binding_failure_matrix.png`
**LaTeX label**: `fig:ch27-binding-failure-matrix`
**Caption**: Binding failure matrix. The same visual scene can fail at object, attribute, count, or relation binding. The audit question is not only whether the answer is wrong, but which word attached to which wrong piece of evidence.

## Prompt

```text
Draw a binding-failure matrix for a machine learning textbook. Use the course's
Zoom-inspired blue-white visual system. LANDSCAPE orientation, wide and spacious.
Match Chapter 11's visual richness: rounded white cards, compact technical
mini-visuals, clear row/column structure, and one soft orange error signal.

CONCEPT:
"Most grounding failures are not 'the model saw nothing'; they are cases where
words attach to the wrong visual pieces." The matrix should show four binding
types using the same small scene.

MAIN COMPOSITION:
Use a 4-row matrix on a large white panel. Each row has three columns:
Binding type, correct claim, failure mode.

ROW 1 — OBJECT BINDING:
Mini-scene: two cups, one left and one right.
Correct: "the left cup"
Failure: pointer selects the right cup.

ROW 2 — ATTRIBUTE BINDING:
Mini-scene: blue cup and red plate.
Correct: "blue cup"
Failure: "red cup" with red attached to plate.

ROW 3 — COUNT BINDING:
Mini-scene: three cups, only two red.
Correct: "two red cups"
Failure: count all cups as three.

ROW 4 — RELATION BINDING:
Mini-scene: cup left of plate.
Correct: "cup left of plate"
Failure: reversed arrow says "plate left of cup."

Use thin blue check lines for correct claim-to-evidence links. Use soft orange
#FF9F43 for the wrong attachment or reversed relation in each failure cell.

RIGHT SIDE CALLOUT:
Add a compact callout card:
"Audit the attachment, not just the final answer."

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, border #CFE3F7, charcoal #1A1A2E,
steel gray #6B7280, and soft orange #FF9F43 only for failure markers. Clean
technical textbook diagram. No dark background, no gradient, no decorative
blobs, no spreadsheet look. Keep text concise.
```

## Review Checklist

- [ ] The matrix has object, attribute, count, and relation rows.
- [ ] Each row uses a concrete mini-scene, not only text.
- [ ] Correct links are blue and failures are orange.
- [ ] Count and relation examples require more than object presence.
- [ ] The callout emphasizes auditing word-to-evidence attachment.
