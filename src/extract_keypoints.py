import sys
import cv2
import numpy as np
import mediapipe as mp

NUM_FRAMES = 30

def video_to_keypoints(video_path, num_frames=NUM_FRAMES):
    """Video -> array of shape (num_frames, 126): 2 hands x 21 dots x (x,y,z)."""
    cap = cv2.VideoCapture(video_path)
    all_frames = []
    with mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            vec = np.zeros((2, 21, 3), dtype=np.float32)  # slot 0 = Left, slot 1 = Right
            if res.multi_hand_landmarks:
                for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    slot = 0 if hd.classification[0].label == "Left" else 1
                    vec[slot] = [[p.x, p.y, p.z] for p in lm.landmark]
            all_frames.append(vec.reshape(-1))
    cap.release()

    if len(all_frames) == 0:
        return np.zeros((num_frames, 126), dtype=np.float32)
    idx = np.linspace(0, len(all_frames) - 1, num_frames).astype(int)
    return np.stack([all_frames[i] for i in idx])

if __name__ == "__main__":
    path = sys.argv[1]
    arr = video_to_keypoints(path)
    np.save("data/test_clip.npy", arr)
    hands_seen = (np.abs(arr).sum(axis=1) > 0).sum()
    print("Shape:", arr.shape)
    print("Frames with a hand detected:", hands_seen, "/", NUM_FRAMES)
