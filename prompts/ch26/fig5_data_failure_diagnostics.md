# Figure 26.5: Data-Induced Failure Diagnostics

**Filename**: `fig_data_failure_diagnostics.png`
**LaTeX label**: `fig:ch26-data-failure-diagnostics`
**Caption**: Data-induced failure diagnostics. A wrong answer may come from visual processing, interface routing, or the behavior curriculum. Data diagnostics use no-image controls, wrong-image controls, counterfactual images, source ablations, style audits, and uncertainty tests to ask what the training data actually taught.

## Prompt

```text
Draw a data-induced failure diagnostics diagram for a machine learning textbook.
Use the course's Zoom-inspired blue-white visual system. LANDSCAPE orientation,
wide and spacious. Match Chapter 11 diagnostic/training figures: concrete input
cards, compact test panels, mask-like overlays, and a clear audit path rather
than a generic flowchart.

CONCEPT:
"A wrong visual answer may be a behavior-curriculum failure." The diagnostic
question is not only whether the image was encoded, but whether the data taught
the model to rely on the image, handle uncertainty, and avoid shortcuts.

MAIN COMPOSITION:
Use a three-column audit board.

LEFT COLUMN — OBSERVED FAILURE:
Show one large white example card:
- Image thumbnail: small red cup on pale table
- User: "What color is the cup?"
- Model answer: "blue"
Place a small soft-orange (#FF9F43) warning triangle next to "blue." This is
the only orange element. Under the card, show a tiny note: "fluent but wrong."

MIDDLE COLUMN — CONTROL TESTS:
Create three stacked diagnostic panels, each a rounded white card with thin blue
border and internal mini-visuals:

1. Image-dependence controls
   Mini-visuals: no-image prompt, wrong-image swap, counterfactual red-to-blue
   cup edit. Label: "Does the answer move with the image?"

2. Data-source controls
   Mini-visuals: source ablation toggle, mixture-ratio sliders, held-out dataset
   family. Label: "Which examples taught the behavior?"

3. Style and uncertainty controls
   Mini-visuals: short-answer vs verbose answer cards, blurred image, teacher
   response watermark. Label: "Evidence or inherited format?"

Use thin blue arrows from the observed failure card into each diagnostic panel.

RIGHT COLUMN — FAILURE FAMILY:
Place a pale-blue results panel titled "Likely data failure." Inside, show three
grouped outcome cards:
- Shortcut learned: answer survives no-image / wrong-image controls
- Teacher artifact inherited: style or hallucination copied from synthetic data
- Uncertainty missing: model guesses when evidence is weak
Add a small bottom note: "prefer causal controls over attention inspection."

AUDIT PATH OVERLAY:
Across the middle and right columns, add a faint blue path line with numbered
badges 1, 2, 3 to make the reading order obvious, similar to Ch11 masking
overlays.

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, light border #CFE3F7, charcoal
#1A1A2E, steel gray #6B7280, and soft orange #FF9F43 only for the warning
marker. Clean technical textbook diagram; no dark background, no gradient, no
decorative blobs, no product analytics dashboard. Text must be sparse and
readable.
```

## Review Checklist

- [ ] The red cup wrong-answer example anchors the whole diagnostic board.
- [ ] Control tests include image dependence, data source, style, and uncertainty.
- [ ] The right panel groups failures into shortcut, teacher artifact, and missing uncertainty.
- [ ] The audit path is clear without becoming a branching maze.
- [ ] Orange is used only for the warning marker.
