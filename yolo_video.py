# ============================================================
#   YOLO Object Detection - Video File Mode
#   KKR GenAI Innovations | https://kkrgenaiinnovations.com/
# ============================================================
# Usage:
#   python yolo_video.py --input videos/airport.mp4 \
#                        --output output/airport_output.avi \
#                        --yolo yolo-coco
# ============================================================

import numpy as np
import argparse
import imutils
import time
import cv2
import os

# ---------------------------------------------------------------
# Step 1: Parse command-line arguments
# ---------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--input",      required=True,  help="path to input video file")
ap.add_argument("-o", "--output",     required=True,  help="path to output video file")
ap.add_argument("-y", "--yolo",       required=True,  help="base path to YOLO directory")
ap.add_argument("-c", "--confidence", type=float, default=0.5,
                help="minimum probability to filter weak detections")
ap.add_argument("-t", "--threshold",  type=float, default=0.3,
                help="threshold for Non-Maximum Suppression")
args = vars(ap.parse_args())

# ---------------------------------------------------------------
# Step 2: Load COCO class labels & assign colours
# ---------------------------------------------------------------
labelsPath = os.path.sep.join([args["yolo"], "coco.names"])
LABELS = open(labelsPath).read().strip().split("\n")
print(f"[INFO] Loaded {len(LABELS)} class labels")

np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(LABELS), 3), dtype="uint8")

# ---------------------------------------------------------------
# Step 3: Load YOLO model
# ---------------------------------------------------------------
weightsPath = os.path.sep.join([args["yolo"], "yolov3.weights"])
configPath  = os.path.sep.join([args["yolo"], "yolov3.cfg"])

print("[INFO] Loading YOLO from disk...")
net = cv2.dnn.readNetFromDarknet(configPath, weightsPath)

ln = net.getLayerNames()
ln = [ln[i - 1] for i in net.getUnconnectedOutLayers()]

# ---------------------------------------------------------------
# Step 4: Open the video stream
# ---------------------------------------------------------------
vs     = cv2.VideoCapture(args["input"])
writer = None
(W, H) = (None, None)

# Count total frames for progress reporting
try:
    prop  = cv2.CAP_PROP_FRAME_COUNT
    total = int(vs.get(prop))
    print(f"[INFO] {total} total frames in video")
except Exception:
    print("[INFO] Could not determine number of frames in video")
    total = -1

# ---------------------------------------------------------------
# Step 5: Loop over video frames
# ---------------------------------------------------------------
while True:
    (grabbed, frame) = vs.read()

    # End of stream
    if not grabbed:
        break

    if W is None or H is None:
        (H, W) = frame.shape[:2]

    # Forward pass
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416),
                                 swapRB=True, crop=False)
    net.setInput(blob)
    start        = time.time()
    layerOutputs = net.forward(ln)
    end          = time.time()

    # Parse detections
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

    # Non-Maximum Suppression
    idxs = cv2.dnn.NMSBoxes(boxes, confidences,
                             args["confidence"], args["threshold"])

    # Draw boxes
    if len(idxs) > 0:
        for i in idxs.flatten():
            (x, y) = (boxes[i][0], boxes[i][1])
            (w, h) = (boxes[i][2], boxes[i][3])
            color  = [int(c) for c in COLORS[classIDs[i]]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{LABELS[classIDs[i]]}: {confidences[i]:.4f}"
            cv2.putText(frame, text, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Initialise video writer on first frame
    if writer is None:
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(args["output"], fourcc, 30,
                                 (frame.shape[1], frame.shape[0]), True)

        if total > 0:
            elap = end - start
            print(f"[INFO] Single frame took {elap:.4f} seconds")
            print(f"[INFO] Estimated total time: {elap * total:.4f} seconds")

    writer.write(frame)

# ---------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------
print("[INFO] Cleaning up...")
writer.release()
vs.release()
