# ============================================================
#   YOLO Object Detection - Image Mode
#   KKR GenAI Innovations | https://kkrgenaiinnovations.com/
# ============================================================
# Usage:
#   python yolo.py --image images/baggage_claim.jpg --yolo yolo-coco
# ============================================================

import numpy as np
import argparse
import time
import cv2
import os

# ---------------------------------------------------------------
# Step 1: Parse command-line arguments
# ---------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image",    required=True,  help="path to input image")
ap.add_argument("-y", "--yolo",     required=True,  help="base path to YOLO directory")
ap.add_argument("-c", "--confidence", type=float, default=0.5,
                help="minimum probability to filter weak detections (default: 0.5)")
ap.add_argument("-t", "--threshold",  type=float, default=0.3,
                help="threshold for Non-Maximum Suppression (default: 0.3)")
args = vars(ap.parse_args())

# ---------------------------------------------------------------
# Step 2: Load COCO class labels
# ---------------------------------------------------------------
labelsPath = os.path.sep.join([args["yolo"], "coco.names"])
LABELS = open(labelsPath).read().strip().split("\n")
print(f"[INFO] Loaded {len(LABELS)} class labels")

# ---------------------------------------------------------------
# Step 3: Assign a unique colour to every class
# ---------------------------------------------------------------
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(LABELS), 3), dtype="uint8")

# ---------------------------------------------------------------
# Step 4: Load the pre-trained YOLO model weights and config
# ---------------------------------------------------------------
weightsPath = os.path.sep.join([args["yolo"], "yolov3.weights"])
configPath  = os.path.sep.join([args["yolo"], "yolov3.cfg"])

print("[INFO] Loading YOLO from disk...")
net = cv2.dnn.readNetFromDarknet(configPath, weightsPath)

# ---------------------------------------------------------------
# Step 5: Load & pre-process the input image
# ---------------------------------------------------------------
image  = cv2.imread(args["image"])
(H, W) = image.shape[:2]

# Determine output layer names (layers with no downstream connections)
ln = net.getLayerNames()
ln = [ln[i - 1] for i in net.getUnconnectedOutLayers()]

# Construct a blob from the image: scale + resize + channel-swap
blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (416, 416),
                              swapRB=True, crop=False)
net.setInput(blob)

# ---------------------------------------------------------------
# Step 6: Forward pass through the network
# ---------------------------------------------------------------
print("[INFO] Running YOLO forward pass...")
start    = time.time()
layerOutputs = net.forward(ln)
end      = time.time()
print(f"[INFO] YOLO took {end - start:.6f} seconds")

# ---------------------------------------------------------------
# Step 7: Parse detections
# ---------------------------------------------------------------
boxes      = []
confidences = []
classIDs   = []

for output in layerOutputs:
    for detection in output:
        scores    = detection[5:]
        classID   = np.argmax(scores)
        confidence = scores[classID]

        if confidence > args["confidence"]:
            # YOLO returns centre (x,y) and (w,h) relative to image size
            box   = detection[0:4] * np.array([W, H, W, H])
            (centerX, centerY, width, height) = box.astype("int")

            # Convert centre to top-left corner
            x = int(centerX - (width / 2))
            y = int(centerY - (height / 2))

            boxes.append([x, y, int(width), int(height)])
            confidences.append(float(confidence))
            classIDs.append(classID)

# ---------------------------------------------------------------
# Step 8: Non-Maximum Suppression (removes duplicate boxes)
# ---------------------------------------------------------------
idxs = cv2.dnn.NMSBoxes(boxes, confidences, args["confidence"], args["threshold"])

# ---------------------------------------------------------------
# Step 9: Draw final detections on the image
# ---------------------------------------------------------------
if len(idxs) > 0:
    for i in idxs.flatten():
        (x, y) = (boxes[i][0], boxes[i][1])
        (w, h) = (boxes[i][2], boxes[i][3])

        color = [int(c) for c in COLORS[classIDs[i]]]
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

        text = f"{LABELS[classIDs[i]]}: {confidences[i]:.4f}"
        cv2.putText(image, text, (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

# ---------------------------------------------------------------
# Step 10: Display result
# ---------------------------------------------------------------
cv2.imshow("YOLO Object Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
