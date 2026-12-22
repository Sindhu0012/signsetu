import sys, json
from collections import deque
import cv2
import numpy as np
import mediapipe as mp
from normalize import normalize_keypoints
from predict import load_model, predict

name = sys.argv[1] if len(sys.argv) > 1 else "transformer"
words = json.load(open("data/words.json"))
model = load_model(name, len(words))

buf = deque(maxlen=60)   # about 2 seconds of frames, resampled to 30 like the training videos
shown, conf, tick = "...", 0.0, 0

cap = cv2.VideoCapture(0)
with mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.5) as hands:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        vec = np.zeros((2, 21, 3), dtype=np.float32)
        if res.multi_hand_landmarks:
            for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                slot = 0 if hd.classification[0].label == "Left" else 1
                vec[slot] = [[p.x, p.y, p.z] for p in lm.landmark]
        buf.append(vec.reshape(-1))

        tick += 1
        if len(buf) >= 30 and tick % 5 == 0:
            arr = np.stack(buf)
            if (np.abs(arr).sum(axis=1) > 0).sum() >= 15:
                idx = np.linspace(0, len(arr) - 1, 30).astype(int)
                w, conf = predict(model, normalize_keypoints(arr[idx]), words)
                shown = w if w else "Not sure, please sign again"
            else:
                shown, conf = "Show your hands...", 0.0

        view = cv2.flip(frame, 1)
        cv2.rectangle(view, (0, 0), (view.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(view, f"{shown}  ({conf*100:.0f}%)", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imshow("SignSetu live - press q to quit", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release()
cv2.destroyAllWindows()
