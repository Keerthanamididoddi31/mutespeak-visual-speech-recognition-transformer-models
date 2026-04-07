# Silent Lip-to-Text Demo

This is a browser-based prototype that converts silent lip movements into text for a small fixed vocabulary using a webcam.

## Current vocabulary
- `GOOD MORNING`
- `YES`
- `NO`
- `HOW ARE YOU`

## Features
- Live webcam feed
- Lip landmark extraction using MediaPipe FaceMesh
- Few-shot word training from the browser UI
- `Capture Word (1s)` mode for more stable prediction
- Live `Current` prediction and running `Transcript`

## Project files
- `index.html` - UI and MediaPipe CDN imports
- `styles.css` - page styling
- `app.js` - webcam, lip landmark processing, training, and prediction logic
- `README.md` - usage and project summary

## How to run
1. Open a terminal in this folder.
2. Start a local server:
   - `python -m http.server 8000`
3. Open `http://localhost:8000` in Chrome or Edge.
4. Allow webcam access in the browser.

## Demo flow
1. Click `Train GOOD MORNING` and mouth the phrase for 2 seconds.
2. Repeat for `YES`, `NO`, and `HOW ARE YOU`.
3. Click `Capture Word (1s)`.
4. Mouth one trained phrase clearly.
5. Read the result in `Current` and `Transcript`.

## Methodology
1. Capture webcam frames in the browser.
2. Extract lip landmarks with MediaPipe FaceMesh.
3. Build normalized lip-shape features from the landmark geometry.
4. Store training samples for each phrase.
5. Compute a centroid per phrase and classify with cosine similarity.
6. Apply confidence and gap thresholds before outputting a prediction.

## Important note
This is a constrained-vocabulary prototype, not a full general lip-reading system. Larger vocabulary and sentence-level lip reading would need a larger dataset and sequence models.
