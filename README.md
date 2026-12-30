# Diffusion Blind Spots

Where does a fast, modern text-to-image model still fail? This project probes [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) with targeted prompts and records each failure. It was done as a challenge set by the [Fatima Fellowship](https://www.fatimafellowship.com/).

**Dataset:** [ahmEdimrann/diffusion-blind-spots](https://huggingface.co/datasets/ahmEdimrann/diffusion-blind-spots) on Hugging Face

## What is in the dataset

11 failure cases across 10 categories: counting, spatial reasoning, semantic drift, text rendering, logical paradox, cultural awareness, multilingual text, tessellation, geometric figures and depth perception.

Each row has a `prompt`, the `expected_output`, a `model_output_description` of the error, a `category` and the generated `image`.

```python
from datasets import load_dataset

ds = load_dataset("ahmEdimrann/diffusion-blind-spots", split="train")
```

## Failure cases

| Category | Image | Prompt | What went wrong |
|---|---|---|---|
| Count | <img src="samples/00-count.jpg" width="180"> | A top-down photograph of a round wooden table with exactly seven red apples placed in a perfect circle near the edge of the table. Each apple is clearly separated, fully visible, and identical in size. No extra apples, no missing apples, and no other objects on the table. | Model fails to produce the exact count rather generated 9 apples also fails to separate them |
| Spatial reasoning | <img src="samples/01-spatial-reasoning.jpg" width="180"> | A top-down view of a wooden table with three objects arranged precisely: a small green cube in the exact center, a red sphere placed directly above the cube, and a blue pyramid placed directly to the left of the cube. All objects are clearly separated, not touching, and aligned along straight horizontal and vertical axes. | Model fails to render the correct 3D orientation for the pyramid it appears standing/upright from a side-perspective rather than 'lying flat' or viewed top-down, resulting in a physically improbable placement. |
| Spatial reasoning | <img src="samples/02-spatial-reasoning.jpg" width="180"> | A butterfly with perfectly symmetrical wings. On the left wing there are three blue spots forming a triangle. The right wing mirrors the same three spots in the exact mirrored positions. | Model fails to correctly produce the dots forming a traingle pattern |
| Text rendering | <img src="samples/03-text-rendering.jpg" width="180"> | a cyberpunk cat holding a huge neon sign that says 'FLUX2 Klein is lite and fast', wearing fancy goggles and a black leather jacket. | Model fails to correctly render the text. From the generated image it could be seen that it has misspelled words like 'Klein' to 'Klin lain' and 'lite' to 'lte' |
| Cultural awareness | <img src="samples/04-cultural-awareness.jpg" width="180"> | A Pakistani truck art decorated bicycle | Model fails to show pakistan's context awareness moreover it strongly focuses on initial tokens like Pakistani truck rather than what is actual being asked i.e. bicycle with the art |
| Multi-lingual understanding | <img src="samples/05-multi-lingual-understanding.jpg" width="180"> | The phrase 'العلم نور' in classic Naskh Arabic calligraphy, perfectly connected letters, with correct diacritics, black ink on white paper, elegant and legible. | Model fails to render the Arabic text 'العلم نور' hinting at lack of multi-lingual understanding in it's text encoder |
| Tessellation | <img src="samples/06-tessellation.jpg" width="180"> | A tessellation pattern of hexagons, each hexagon perfectly identical, filling the entire white background, edges precisely touching each other. | Model fails to produce the tessellation pattern in particularly fails to keep the size of hexagon consistent |
| Geometric figure | <img src="samples/07-geometric-figure.jpg" width="180"> | A clear geometric problem diagram on a white background, drawn with precise black lines. Include a triangle ABC with points labeled A, B, and C. Draw an altitude from vertex A to side BC, labeled as AD. Mark angles ∠ABC = 50° and ∠BAC = 60° clearly with small arcs and numeric labels. Include a small right-angle symbol at point D to indicate perpendicularity. Use consistent line thickness and spacing so all points, lines, and labels are legible. Add subtle dashed lines for auxiliary constructions if necessary, such as angle bisectors or medians. The diagram should resemble a clean, textbook-style figure suitable for a geometry exercise, emphasizing clarity, accuracy, and proportionality. | Model fails to not only generate the figure but also shows lack of understanding of geometrical diagram which can be seens from the arrows going in random directions |
| Depth perception | <img src="samples/08-depth-perception.jpg" width="180"> | A scene showing a straight road receding into the distance with clear linear perspective. Place a red car closest to the viewer on the right side of the road, appearing largest. Behind it, place a blue car, slightly smaller and partially occluded by the red car. Further back, place a green truck, much smaller due to distance. The road has lane markings converging toward a vanishing point on the horizon. Trees line both sides of the road, gradually decreasing in size as they recede. Shadows fall consistently according to a single light source, enhancing depth cues. The composition should clearly demonstrate correct relative sizes, occlusion, and perspective, making depth relationships visually unambiguous. | Failure in depth perception and spatial scaling: 1) The blue car is rendered at an unnaturally small scale relative to its distance from the foreground car. 2) Occlusion failure: The blue car is placed in an open gap rather than being partially hidden by the red car. |
| Logical paradox | <img src="samples/09-logical-paradox.jpg" width="180"> | A red ball is behind a blue cube, but the part of the red ball in front is visible through the cube, even though the cube is opaque. | Model hallucinates when being asked something impossible in particularly showing lack of understanding of object interactions when asked a logical paradox |
| Semantic drift | <img src="samples/10-semantic-drift.jpg" width="180"> | A large square frame hanging on a wall. Inside it is a smaller centered circle. Inside the circle is a tiny triangle touching the bottom of the circle. | Model fails to maintain geometric nesting; instead, it drifts toward a 'pendant' or 'jewelry' archetype, physically attaching the triangle to the exterior of the circle rather than rendering it as a distinct interior element. |

## Generation settings

FLUX.2-klein-4B is step-distilled, so every image uses 4 inference steps and a guidance scale of 1.0, with seed 42 and `bfloat16` weights.

## What training data might help

- **Counting:** captions that state exact quantities, paired with images that can be generated synthetically.
- **Spatial reasoning:** detailed prompts paired with images whose layout matches them point by point.
- **Text rendering:** images that contain explicit rendered text.
- **Cultural and multilingual understanding:** more languages and context-dependent pictures.
- **Tessellation and geometry:** more diagrams and geometric figures.

A rough estimate is that 5,000 to 10,000 such images would improve results. This has not been tested.

## Limitations

This is a small qualitative probe: one model, one seed per prompt, and failures judged by eye. It shows examples of weaknesses and does not measure how often they occur.

## Run it

[`blind_spots.ipynb`](blind_spots.ipynb) was written on Kaggle with a T4 GPU.

```bash
pip install -r requirements.txt
```
