# Figure 26.4: Data Mixture as Hidden Curriculum

**Filename**: `fig_data_mixture_curriculum.png`
**LaTeX label**: `fig:ch26-data-mixture-curriculum`
**Caption**: Data mixture as hidden curriculum. A VLM's data mixture allocates training pressure across captions, VQA, OCR/document tasks, reasoning, grounding, text-only rehearsal, safety, and hard negatives. The percentages are illustrative, not recommended defaults.

## Prompt

```text
Draw a data-mixture curriculum diagram for a machine learning textbook. Use the
course's Zoom-inspired blue-white visual system. LANDSCAPE orientation, wide and
spacious. Match Chapter 11 roadmap and packing/masking figures: a central
training pipeline, signal bands, compact dataset mini-illustrations, and one
orange emphasis.

CONCEPT:
"A data mixture is both a curriculum and an objective." The figure should show
that mixture weights allocate training pressure across behaviors; the output is
not a single score but a changed behavior profile.

MAIN COMPOSITION:
Use a left-to-right pipeline with three layers of information.

LEFT — DATA SOURCES:
Stack seven rounded white dataset cards. Each card has a tiny blue mini-visual:
- Captions: image plus short text line
- VQA: question mark and answer chip
- OCR / Doc: document page with highlighted text
- Reasoning: chain of two steps
- Grounding: phrase connected to a box
- Text-only rehearsal: plain instruction card
- Safety / hard negatives: shield plus contrast pair

CENTER — MIXTURE AS CURRICULUM:
The dataset cards flow into a large pale-blue mixer panel labeled "mixture
weights lambda_k." Inside the panel, show seven horizontal weight bars with
different lengths. Use pale blue bars and thin blue outlines. Put one soft
orange (#FF9F43) slider handle on a single bar and label it "training pressure."
This is the only orange element.

BELOW CENTER — SIGNAL BAND:
Under the mixer, draw a horizontal band labeled "practice distribution." Split
the band into segments that roughly align with the dataset cards. Add a small
note: "illustrative ratios, not defaults."

RIGHT — TRAINING AND BEHAVIOR PROFILE:
From the mixer, arrow into a rounded "multimodal SFT" model card with a small
transformer stack inside. From the model, arrow into a behavior profile panel.
The profile panel contains five blue capability bars:
description, answering, reading, grounding, safety.
Add small gray tradeoff arrows between bars to show that increasing one data
stream can affect others.

BOTTOM LESSON STRIP:
"Changing the mixture changes what the model practices."

STYLE:
Use primary blue #2D8CFF, pale blue #E8F4FD, border #CFE3F7, charcoal #1A1A2E,
steel gray #6B7280, and soft orange #FF9F43 for one training-pressure handle
only. Clean technical textbook diagram, not a business dashboard. No pie charts,
donut charts, dark background, gradients, or decorative blobs. Keep labels short
and legible.
```

## Review Checklist

- [ ] Dataset cards contain concrete mini-visuals, not only text labels.
- [ ] Mixture weights are shown as training pressure, not recommended ratios.
- [ ] The practice-distribution band connects data mixture to training.
- [ ] The behavior profile shows multiple capabilities and tradeoffs.
- [ ] Orange is reserved for the training-pressure handle.
