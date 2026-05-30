# Figure 24.2: Language as a Visual Query Interface

**Filename**: `fig_language_visual_query_interface.png`
**LaTeX label**: `fig:ch24-language-query-interface`
**Caption**: Language as a visual query interface. The same aligned embedding space supports zero-shot classification, image-to-text retrieval, and text-to-image retrieval by comparing image embeddings with prompt or caption embeddings.

## Prompt

```text
Draw a wide conceptual systems diagram for a graduate-level machine learning textbook.
Use the course's Zoom-inspired blue-white visual system.
LANDSCAPE orientation, wide and spacious.

CONCEPT:
Show how cross-modal alignment turns language into a query interface for visual embeddings. The same shared space supports zero-shot classification, image-to-text retrieval, and text-to-image retrieval.

MAIN COMPOSITION:
Create a central shared embedding space with three workflow lanes around it.

CENTER -- SHARED EMBEDDING SPACE:
Draw a large pale-blue coordinate plane or soft grid labeled "shared image-text space". Place several small image embedding dots and text embedding dots. Use thin connector lines showing nearby image-text pairs. Highlight one image dot for a table scene and one text dot "a photo of a cup" as close neighbors.

LEFT LANE -- ZERO-SHOT CLASSIFICATION:
Show a table image thumbnail entering the shared space. Beside it, show three prompt cards:
- "a photo of a cup"
- "a photo of a plate"
- "a photo of a dog"
Show similarity bars, with "cup" highest. Use the single orange accent only on the winning "cup" bar or prompt.

TOP LANE -- TEXT-TO-IMAGE RETRIEVAL:
Show a query card "small red cup" pointing into the shared space, then returning three image thumbnails ranked 1, 2, 3. The first thumbnail should show the table cup.

RIGHT LANE -- IMAGE-TO-TEXT RETRIEVAL:
Show an image thumbnail pointing into the shared space, then returning three caption cards ranked 1, 2, 3. The top caption should be "table setting with cups".

BOTTOM STRIP:
Add a summary banner:
"Alignment makes visual representations searchable by language."

STYLE:
- Background: #FAFCFF
- Primary blue: #2D8CFF
- Light border: #CFE3F7
- Pale fills: stepped blues #B7D9F2, #D9EDFB, #E8F4FD
- Orange accent: #FF9F43 — use only on the winning cup match in the zero-shot lane
- Text: #1A1A2E for headers, #6B7280 for annotations
- Clean sans-serif typography
- No gradients, no dark background, no 3D, no glow

IMPORTANT:
- Do not show a chatbot, decoder, or LLM generation.
- Do not use brand logos or real UI screenshots.
- Keep the shared space central and visually connected to all three lanes.
- Make all three capabilities distinct: zero-shot, text-to-image, image-to-text.
- Use exactly one orange focal element: the winning cup match.
- Avoid empty corners; every lane should contain mini-illustrations and labels.
- All text must be readable at 50% PDF width.
- Keep arrows simple and directional.
```

## Review Checklist

- [ ] Central shared image-text embedding space is visible
- [ ] Zero-shot classification lane includes class prompts and similarity bars
- [ ] Text-to-image retrieval lane starts from a language query
- [ ] Image-to-text retrieval lane starts from an image
- [ ] The table/cup running example appears
- [ ] Bottom strip states that language searches visual representations
- [ ] Exactly one orange accent marks the winning cup match
- [ ] No chatbot, decoder, logos, screenshots, gradients, dark background, or 3D effects
