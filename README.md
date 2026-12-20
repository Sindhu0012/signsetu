# SignSetu

A bridge between deaf and hearing people. Recognises Indian Sign Language (ISL) words from a webcam and speaks them in English, Hindi and Telugu.

## Progress
- [x] Environment, repo, MediaPipe hand tracking
- [x] Keypoint extraction pipeline (video -> 30 frames x 126 numbers)
- [x] Hand normalization (position and size independent)
- [x] INCLUDE-50 keypoints built from Zenodo (only the 50-word subset)
- [x] Model 1: MLP
- [ ] Model 2: GRU
- [ ] Model 3: Transformer
- [ ] Official INCLUDE-50 train/test split and paper comparison
- [ ] Live webcam demo (Gradio)
- [ ] Voice output: English, Hindi, Telugu
- [ ] "Not sure, please sign again" confidence threshold

## Pipeline
Webcam/video -> MediaPipe hand landmarks -> normalize -> PyTorch model -> word -> text and voice

## Privacy
Only hand landmarks are processed, never the face or raw video.
