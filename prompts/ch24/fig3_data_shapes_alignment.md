# Figure 24.3: Data Shapes Alignment

**Filename**: `fig_data_shapes_alignment.png`
**LaTeX label**: `fig:ch24-data-shapes-alignment`
**Caption**: Data shapes alignment. Raw web pairs contain noisy captions, duplicates, missing attributes, and imbalanced concepts. Filtering and metadata curation change which visual-language associations become dense enough to learn.

## Prompt

```text
Draw a wide data pipeline diagram for a graduate-level machine learning textbook.
Use the course's Zoom-inspired blue-white visual system.
LANDSCAPE orientation, wide and spacious.

CONCEPT:
Show that cross-modal alignment is shaped by data distribution, not only by the contrastive loss. Raw web image-text pairs are filtered and curated, changing which concepts become learnable.

MAIN COMPOSITION:
Create a left-to-right pipeline with four major stages.

STAGE 1 -- RAW WEB PAIRS:
Show a dense pile of mixed image-caption cards. Include small examples:
- image of table, caption "IMG_4932"
- image of cup, caption "buy ceramic mug now"
- duplicate dog photos
- diagram with missing caption
- image with caption "table setting with plates"
Add small warning tags: "noise", "duplicates", "missing attributes", "imbalance".

STAGE 2 -- FILTERING:
Show a funnel or sieve labeled "filter / deduplicate / score". Cards pass through it. Some rejected cards fall into a pale side bin labeled "removed mismatches".

STAGE 3 -- METADATA CURATION:
Show a balancing board or grouped bins labeled "concept coverage", "language coverage", "source mix", "attribute coverage". Use checkmarks and small count bars.

STAGE 4 -- ALIGNED SPACE:
Show a clean shared embedding space with denser clusters for "cup", "plate", "dog", and a smaller sparse cluster "rare concept". Draw image and text dots paired together.

CALLOUT:
Place a compact callout near the aligned space:
"The loss says how to align; the data says what can align."
Use the single orange accent only on this callout.

BOTTOM STRIP:
Add a summary banner:
"Filtering, balancing, and caption coverage become part of the method."

STYLE:
- Background: #FAFCFF
- Primary blue: #2D8CFF
- Light border: #CFE3F7
- Pale fills: stepped blues #B7D9F2, #D9EDFB, #E8F4FD
- Orange accent: #FF9F43 — use only on the central data-method callout
- Text: #1A1A2E for headers, #6B7280 for annotations
- Clean sans-serif typography
- No gradients, no dark background, no 3D, no glow

IMPORTANT:
- Do not name specific datasets in the figure; keep it general.
- Do not make raw data look clean; it should visibly contain noise and imbalance.
- Include mini-illustrations inside cards, not plain empty rectangles.
- Keep the pipeline direction clear from raw pairs to aligned space.
- Use exactly one orange focal element: the data-method callout.
- All labels must be readable at 50% PDF width.
- Fill the full canvas width.
- Avoid implying filtering is perfect; keep a sparse rare-concept cluster.
```

## Review Checklist

- [ ] Raw web pairs show noise, duplicates, missing attributes, and imbalance
- [ ] Filtering/deduplication stage is visible
- [ ] Metadata curation or balancing stage is visible
- [ ] Final aligned space shows dense and sparse concept clusters
- [ ] The callout says data determines what can align
- [ ] The bottom strip states filtering and coverage are part of the method
- [ ] Exactly one orange accent appears on the callout
- [ ] No dataset logos, dark background, gradients, 3D, or empty boxes
