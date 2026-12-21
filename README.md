# SignSetu

A bridge between deaf and hearing people. Recognises Indian Sign Language (ISL) words from a webcam and speaks them in English, Hindi and Telugu.

## Progress
- [x] Environment, repo, MediaPipe hand tracking
- [x] Keypoint extraction pipeline (video -> 30 frames x 126 numbers)
- [x] Hand normalization (position and size independent)
- [x] Models: MLP, GRU, Transformer (src/models.py)
- [x] Data augmentation: mirror, rotation, speed, noise
- [x] "Not sure, please sign again" confidence threshold
- [x] Evaluation script: results table, confusion matrix
- [ ] Full INCLUDE-50 keypoints (extraction running)
- [ ] Official INCLUDE-50 train/test split and paper comparison
- [ ] Live webcam demo (Gradio)
- [ ] Voice output: English, Hindi, Telugu
- [ ] Test on real people

## Pipeline
Webcam/video -> MediaPipe hand landmarks -> normalize -> PyTorch model -> word (or "not sure") -> text and voice

## Privacy
Only hand landmarks are processed, never the face or raw video.
