# ============================================================
#   YOLO Object Detection - Real-Time Webcam Mode
#   KKR GenAI Innovations | https://kkrgenaiinnovations.com/
# ============================================================
# Usage:
#   python real_time_object_detection.py --yolo yolo-coco
#
# Press 'q' to quit the live feed.
# ============================================================

import numpy as np
import argparse
import imutils
import time
import cv2
import os

# ---------------------------------------------------------------
# Step 1: Parse arguments
# ---------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("-y", "--yolo",       required=True,
                help="base path to YOLO directory")
ap.add_argument("-c", "--confidence", type=float, default=0.5,
                help="minimum probability to filter weak detections")
ap.add_argument("-t", "--threshold",  type=float, default=0.3,
                help="threshold for Non-Maximum Suppression")
args = vars(ap.parse_args())

# ---------------------------------------------------------------
# Step 2: Load labels and model
# ---------------------------------------------------------------
labelsPath = os.path.sep.join([args["yolo"], "coco.names"])
LABELS = open(labelsPath).read().strip().split("\n")

np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(LABELS), 3), dtype="uint8")

weightsPath = os.path.sep.join([args["yolo"], "yolov3.weights"])
configPath  = os.path.sep.join([args["yolo"], "yolov3.cfg"])

print("[INFO] Loading YOLO from disk...")
net = cv2.dnn.readNetFromDarknet(configPath, weightsPath)

ln = net.getLayerNames()
ln = [ln[i - 1] for i in net.getUnconnectedOutLayers()]

# ---------------------------------------------------------------
# Step 3: Open the webcam
# ---------------------------------------------------------------
print("[INFO] Starting video stream...")
vs = cv2.VideoCapture(0)      # 0 = default webcam; change to 1, 2 … for others
time.sleep(2.0)               # allow camera sensor to warm up

# ---------------------------------------------------------------
# Step 4: Process each frame in real time
# ---------------------------------------------------------------
while True:
    (ret, frame) = vs.read()
    if not ret:
        print("[WARNING] Could not read frame from webcam. Exiting.")
        break

    frame = imutils.resize(frame, width=600)
    (H, W) = frame.shape[:2]

    # YOLO forward pass
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416),
                                 swapRB=True, crop=False)
    net.setInput(blob)
    layerOutputs = net.forward(ln)

    boxes       = []
    confidences = []
    classIDs    = []

    for output in layerOutputs:
        for detection in output:
            scores     = detection[5:]
            classID    = np.argmax(scores)
            confidence = scores[classID]

            if confidence > args["confidence"]:
                box = detection[0:4] * np.array([W, H, W, H])
                (centerX, centerY, width, height) = box.astype("int")
                x = int(centerX - (width / 2))
                y = int(centerY - (height / 2))
                boxes.append([x, y, int(width), int(height)])
                confidences.append(float(confidence))
                classIDs.append(classID)

    idxs = cv2.dnn.NMSBoxes(boxes, confidences,
                             args["confidence"], args["threshold"])

    if len(idxs) > 0:
        for i in idxs.flatten():
            (x, y) = (boxes[i][0], boxes[i][1])
            (w, h) = (boxes[i][2], boxes[i][3])
            color  = [int(c) for c in COLORS[classIDs[i]]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{LABELS[classIDs[i]]}: {confidences[i]:.4f}"
            cv2.putText(frame, text, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow("YOLO Real-Time Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------
vs.release()
cv2.destroyAllWindows()
