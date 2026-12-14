import cv2, time

cap = cv2.VideoCapture(0)
fps = 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter("data/test_clip.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

print("Recording 3 seconds... wave or sign something now")
start = time.time()
while time.time() - start < 3:
    ok, frame = cap.read()
    if not ok:
        break
    out.write(frame)
    cv2.imshow("REC (3 sec)", cv2.flip(frame, 1))
    cv2.waitKey(1)
cap.release()
out.release()
cv2.destroyAllWindows()
print("Saved data/test_clip.mp4")
