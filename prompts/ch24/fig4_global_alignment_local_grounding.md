# Figure 24.4: Global Alignment vs Local Grounding

**Filename**: `fig_global_alignment_local_grounding.png`
**LaTeX label**: `fig:ch24-global-vs-local-grounding`
**Caption**: Global alignment versus local grounding. A model may correctly match the whole image to a broad caption while giving similar scores to hard negatives that swap color or relation. The image is searchable by language, but not every phrase is grounded in the right region.

## Prompt

```text
Draw a wide contrast diagram for a graduate-level machine learning textbook.
Use the course's Zoom-inspired blue-white visual system.
LANDSCAPE orientation, wide and spacious.

CONCEPT:
Show the central tension of the chapter: global image-caption alignment can succeed while local phrase grounding fails. Use a table scene with a small red cup on the left of a blue plate.

MAIN COMPOSITION:
Split the canvas into two large side-by-side panels with a shared image in the middle or repeated in both panels.

LEFT PANEL -- GLOBAL ALIGNMENT SUCCEEDS:
Show the full table image: plate, glasses, and a small red cup on the left of a blue plate. Beside it, show a broad caption card:
"a table setting with plates, glasses, and cups"
Draw a high similarity score bar labeled "high score". Use pale blue success styling, not orange.
Add a tiny similarity matrix with the broad caption as the clear top match.

RIGHT PANEL -- LOCAL GROUNDING FAILS:
Show the same table image with two small zoom callouts: one around the red cup, one around the blue plate. Beside it, show three hard-negative caption cards with nearly equal score bars:
1. "small red cup left of blue plate"
2. "small blue cup left of red plate"
3. "blue plate left of red cup"
Use the single orange accent on the correct phrase "red cup" inside caption 1 or on the red cup zoom callout, but keep the score bars nearly equal to signal failure.

CENTER LABEL:
Between panels, add a vertical separator labeled:
"image-level similarity != word-region binding"

BOTTOM STRIP:
Add a summary banner:
"A queryable image embedding is not the same as grounded visual understanding."

STYLE:
- Background: #FAFCFF
- Primary blue: #2D8CFF
- Light border: #CFE3F7
- Pale fills: stepped blues #B7D9F2, #D9EDFB, #E8F4FD
- Orange accent: #FF9F43 — use only on the correct local phrase or red cup callout
- Text: #1A1A2E for headers, #6B7280 for annotations
- Clean sans-serif typography
- No gradients, no dark background, no 3D, no glow

IMPORTANT:
- The left panel must clearly look successful.
- The right panel must clearly show near-tie scores among hard negatives.
- Keep the table scene simple but include the red cup left of a blue plate.
- Do not show bounding boxes as perfect ground truth for the model; use them as diagnostic callouts.
- Use exactly one orange focal element: the correct local phrase or red cup callout.
- All text must be readable at 50% PDF width.
- Fill the full canvas width with no large empty regions.
- Do not include a generative answer or chatbot.
```

## Review Checklist

- [ ] Left panel shows broad caption matching the full image successfully
- [ ] Right panel shows hard negatives with similar scores
- [ ] The running example includes a small red cup left of a blue plate
- [ ] The distinction between image-level similarity and word-region binding is explicit
- [ ] Bottom strip states that queryable embedding is not grounded understanding
- [ ] Exactly one orange accent marks the local phrase or cup callout
- [ ] No chatbot, dark background, gradients, 3D, or cluttered unreadable text
- [ ] All score bars and captions are readable at 50% PDF width
