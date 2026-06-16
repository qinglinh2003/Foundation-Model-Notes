# Figure 27.2: Object Hallucination Versus Binding Failure

**Filename**: `fig_hallucination_vs_binding.png`
**LaTeX label**: `fig:ch27-hallucination-vs-binding`
**Caption**: Object hallucination versus binding failure. Hallucination claims an absent object is present. Binding failure can occur even when all objects are present, such as attaching ``red'' to the cup when the red object is actually the plate.

## Prompt

```text
Draw a side-by-side failure comparison diagram for a machine learning textbook.
Use the course's Zoom-inspired blue-white visual system. LANDSCAPE orientation,
wide and spacious. Match Chapter 11's style: rounded white panels, concrete
mini-scenes inside each panel, sparse labels, and one soft orange warning signal.

CONCEPT:
"Hallucination is only one grounding failure. Binding can fail even when all
objects are present." The figure should make the difference visually obvious.

MAIN COMPOSITION:
Use two large panels side by side with a thin vertical divider.

LEFT PANEL — OBJECT HALLUCINATION:
Title: "Absent object claimed."
Show a tabletop image with a red cup and blue plate, but no spoon. Next to it,
show an assistant answer bubble:
"There is a spoon on the table."
Draw a dotted search outline where a spoon might be, with an orange warning
badge labeled "unsupported object claim." Keep the image itself calm and clean.

RIGHT PANEL — BINDING FAILURE:
Title: "Wrong word attached."
Show a tabletop image where the cup is blue and the plate is red. Next to it,
show an assistant answer bubble:
"The cup is red."
Draw a blue pointer from "cup" to the cup region and an orange misbinding pointer
from "red" to the plate region, crossing toward the answer. Add a small label:
"attribute attached to wrong object."

BOTTOM COMPARISON STRIP:
Add a two-column lesson strip:
Hallucination: "object not supported"
Binding failure: "object exists, claim attaches wrong"

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, border #CFE3F7, charcoal #1A1A2E,
steel gray #6B7280, and soft orange #FF9F43 only for unsupported/misbinding
warnings. No dark background, no gradient, no decorative blobs, no cluttered
dashboard. Keep each panel readable at textbook width.
```

## Review Checklist

- [ ] The left panel has no spoon but the answer claims one.
- [ ] The right panel has all objects present but the color attaches wrong.
- [ ] Hallucination and binding failure are visually distinct.
- [ ] Orange marks only unsupported or misattached claims.
- [ ] The bottom strip states the conceptual difference clearly.
