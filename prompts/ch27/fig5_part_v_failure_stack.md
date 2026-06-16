# Figure 27.5: Part V Failure Stack

**Filename**: `fig_part_v_failure_stack.png`
**LaTeX label**: `fig:ch27-part-v-failure-stack`
**Caption**: Part V failure stack. A visual answer can fail because evidence did not survive encoding, did not align with language, did not reach generation, was not taught as the right behavior, failed to bind locally, or failed during grounded reasoning. Ch27 closes the stack by auditing generated claims against visual evidence.

## Prompt

```text
Draw a Part V failure-stack diagram for a machine learning textbook. Use the
course's Zoom-inspired blue-white visual system. LANDSCAPE orientation, wide and
spacious. Match Chapter 11's closing/summary figure style: layered technical
cards, concrete mini-visuals inside each layer, clean arrows, and one soft orange
"first broken layer" audit marker.

CONCEPT:
"Part V closes by stacking the visual failure layers: encoding, alignment,
interface, data behavior, grounding/binding, and reasoning." The figure should
connect Chapters 23-27 into one audit stack.

MAIN COMPOSITION:
Use a vertical stack in the center-left, with a final answer card on the right.

STACK LAYERS:
1. Ch23 Encoding — image becomes visual tokens.
   Mini-visual: patch grid with small red cup tokens.
2. Ch24 Alignment — tokens align with words.
   Mini-visual: word chips "red / cup / left" connected to tokens.
3. Ch25 Interface — evidence enters LLM generation.
   Mini-visual: visual capsules feeding a transformer stack.
4. Ch26 Data Behavior — training teaches response style.
   Mini-visual: caption, VQA, instruction examples as tiny cards.
5. Ch27 Grounding / Binding — words attach to evidence.
   Mini-visual: answer phrase chips connected to cup/plate regions.
6. Ch27 Visual Reasoning — claims compose into an answer.
   Mini-visual: relation arrow and count/check reasoning tokens.

RIGHT PANEL — GENERATED ANSWER:
Show an assistant output card:
"The small red cup is left of the plate."
Below it, show a compact audit question:
"Which layer first broke?"

AUDIT MARKER:
Use one soft orange (#FF9F43) marker labeled "first broken layer" placed beside
the grounding/binding layer. It should look movable, as if the auditor can place
it on any layer.

BOTTOM LESSON STRIP:
"A correct-looking answer is not enough; trace claims back through the stack."

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, border #CFE3F7, charcoal #1A1A2E,
steel gray #6B7280, and soft orange #FF9F43 only for the audit marker. Clean
technical textbook diagram. No dark background, no gradient, no decorative
blobs, no dense benchmark list. Keep chapter labels visible but not dominant.
```

## Review Checklist

- [ ] The stack explicitly maps Ch23, Ch24, Ch25, Ch26, and Ch27 layers.
- [ ] Each layer contains a concrete mini-visual tied to the red cup example.
- [ ] The right panel shows the generated answer being audited.
- [ ] Orange marks only the first-broken-layer audit marker.
- [ ] The lesson strip closes Part V with claim tracing.
