# Figure 24.1: Contrastive Image-Text Learning

**Filename**: `fig_contrastive_image_text_learning.png`
**LaTeX label**: `fig:ch24-contrastive-learning`
**Caption**: Contrastive image-text learning. A batch contains $N$ images and $N$ captions. The diagonal of the similarity matrix contains matched pairs; off-diagonal entries act as negatives. Training raises diagonal scores and lowers mismatched scores.

## Prompt

```text
Draw a wide technical diagram for a graduate-level machine learning textbook.
Use the course's Zoom-inspired blue-white visual system.
LANDSCAPE orientation, wide and spacious.

CONCEPT:
Show CLIP-style contrastive image-text learning with a batch of matched images and captions. The figure should make the diagonal positives and off-diagonal negatives immediately clear.

MAIN COMPOSITION:
Use a three-part layout across the full width.

LEFT PANEL -- IMAGE BATCH:
Show four simple image thumbnails stacked vertically, labeled I1, I2, I3, I4. Use clean flat mini-illustrations:
- I1: table setting with a small cup
- I2: city street
- I3: dog in a park
- I4: laptop on a desk
Under the stack, show a small encoder block labeled "image encoder f_v" producing normalized blue vector capsules z1, z2, z3, z4.

RIGHT PANEL -- TEXT BATCH:
Show four caption cards stacked vertically, labeled c1, c2, c3, c4:
- "table setting with small cup"
- "city street"
- "dog in a park"
- "laptop on a desk"
Under the stack, show a small encoder block labeled "text encoder f_t" producing normalized blue vector capsules u1, u2, u3, u4.

CENTER PANEL -- SIMILARITY MATRIX:
Place a 4 x 4 matrix labeled "S_ij = z_i dot u_j / tau". Rows are z1-z4 and columns are u1-u4. Highlight the diagonal cells as matched pairs. Use the single orange accent on the diagonal path or diagonal cells only. Off-diagonal cells should be pale blue and labeled "negatives" with a small bracket.

TRAINING ARROWS:
Add upward arrows near diagonal cells labeled "raise matched scores" and downward arrows near off-diagonal cells labeled "lower mismatches". Include a tiny note: "batch = implicit classification task".

BOTTOM STRIP:
Add a summary banner:
"Captions supervise alignment: correct pairs close, wrong pairs far."

STYLE:
- Background: #FAFCFF
- Primary blue: #2D8CFF
- Light border: #CFE3F7
- Pale fills: stepped blues #B7D9F2, #D9EDFB, #E8F4FD
- Orange accent: #FF9F43 — use only on the diagonal positive pairs
- Text: #1A1A2E for headers, #6B7280 for annotations
- Clean sans-serif typography
- No gradients, no dark background, no 3D, no glow

IMPORTANT:
- Do not use real brand logos or photorealistic images.
- Keep equations short and readable; use "dot" if symbols become cluttered.
- Make the diagonal positive structure visually dominant.
- Do not make the matrix too dense; 4 x 4 is enough.
- Use exactly one orange focal system: the diagonal positives.
- All text must be readable at 50% PDF width.
- Fill the full canvas width with balanced panels.
- Do not imply a generative LLM is involved; this is dual-encoder alignment only.
```

## Review Checklist

- [ ] Four image thumbnails and four caption cards are visible
- [ ] Separate image and text encoders are shown
- [ ] A 4 x 4 similarity matrix appears in the center
- [ ] Diagonal cells are clearly the positive matched pairs
- [ ] Off-diagonal cells are labeled or bracketed as negatives
- [ ] The formula S_ij = z_i dot u_j / tau is visible
- [ ] The bottom strip states the contrastive alignment lesson
- [ ] Only the diagonal positives use orange
- [ ] No logos, dark background, gradients, 3D, or photorealistic clutter
