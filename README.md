# 🎯 Object Detection with YOLO (You Only Look Once)

<div align="center">

![YOLO Object Detection](https://img.shields.io/badge/YOLO-v3-blue?style=for-the-badge&logo=opencv)
![Python](https://img.shields.io/badge/Python-3.7%2B-yellow?style=for-the-badge&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-green?style=for-the-badge&logo=opencv)
![License](https://img.shields.io/badge/License-MIT-red?style=for-the-badge)

**A beginner-friendly, step-by-step guide to real-time object detection using YOLOv3, OpenCV, and Python**

*Presented by [KKR GenAI Innovations](https://kkrgenaiinnovations.com/) — Empowering Tomorrow*

---

[![Website](https://img.shields.io/badge/🌐_Website-kkrgenaiinnovations.com-0077B5?style=flat-square)](https://kkrgenaiinnovations.com/)
[![Twitter/X](https://img.shields.io/badge/🐦_Twitter-@kkr__genai__-1DA1F2?style=flat-square)](https://x.com/kkr_genai_)
[![Facebook](https://img.shields.io/badge/📘_Facebook-kkrgenaiinnovations-1877F2?style=flat-square)](https://www.facebook.com/kkrgenaiinnovations)
[![Instagram](https://img.shields.io/badge/📸_Instagram-@kkrgenaiinnovations-E4405F?style=flat-square)](https://www.instagram.com/kkrgenaiinnovations/)
[![LinkedIn](https://img.shields.io/badge/💼_LinkedIn-KKR_GenAI_Innovations-0077B5?style=flat-square)](https://www.linkedin.com/company/kkr-genai-innovations/about/)
[![WhatsApp](https://img.shields.io/badge/💬_WhatsApp-+1_470--861--6312-25D366?style=flat-square)](https://wa.me/14708616312)

</div>

---

## 📋 Table of Contents

1. [What is YOLO?](#-what-is-yolo)
2. [How YOLO Works (Simple Explanation)](#-how-yolo-works-simple-explanation)
3. [Project Structure](#-project-structure)
4. [Prerequisites](#-prerequisites)
5. [Step-by-Step Setup](#-step-by-step-setup)
6. [Running the Project](#-running-the-project)
   - [Mode 1: Image Detection](#mode-1--image-detection)
   - [Mode 2: Video Detection](#mode-2--video-file-detection)
   - [Mode 3: Real-Time Webcam](#mode-3--real-time-webcam-detection)
7. [Expected Output Examples](#-expected-output-examples)
8. [Understanding the Code](#-understanding-the-code)
9. [COCO Dataset — 80 Object Classes](#-coco-dataset--80-object-classes)
10. [Common Errors & Fixes](#-common-errors--fixes)
11. [Limitations & Improvements](#-limitations--improvements)
12. [About KKR GenAI Innovations](#-about-kkr-genai-innovations)

---

## 🧠 What is YOLO?

**YOLO** stands for **You Only Look Once** — a real-time object detection algorithm that is:

| Feature | YOLO | Traditional Methods |
|--------|------|---------------------|
| Speed | ⚡ Very Fast (45+ FPS) | 🐢 Slow (< 5 FPS) |
| Approach | Single pass through network | Multiple passes / sliding window |
| Best For | Real-time video & webcam | High-accuracy offline tasks |
| Accuracy | Good (80 COCO classes) | Can be very high |

> **Simple analogy:** Instead of scanning an image many times in small windows (like reading a book word-by-word), YOLO looks at the **entire image just once** and predicts all objects simultaneously — hence the name!

---

## 🔍 How YOLO Works (Simple Explanation)

```
┌─────────────────────────────────────────────────────────┐
│                     INPUT IMAGE                          │
│                                                          │
│   Step 1: Divide into S × S grid (e.g., 13×13)          │
│                                                          │
│   ┌───┬───┬───┐                                          │
│   │   │ 🚗│   │  ← Each cell predicts:                   │
│   ├───┼───┼───┤    • Bounding box (x, y, w, h)           │
│   │🐕 │   │👤 │    • Confidence score                     │
│   ├───┼───┼───┤    • Class probabilities (80 classes)     │
│   │   │   │   │                                          │
│   └───┴───┴───┘                                          │
│                                                          │
│   Step 2: Filter by confidence threshold (e.g., 0.5)     │
│                                                          │
│   Step 3: Non-Maximum Suppression (remove duplicates)    │
│                                                          │
│   Step 4: Draw coloured bounding boxes + labels          │
└─────────────────────────────────────────────────────────┘
```

### Key Terms for Beginners

| Term | What It Means |
|------|---------------|
| **Bounding Box** | A rectangle drawn around a detected object |
| **Confidence Score** | How sure the model is (0.0 = not sure, 1.0 = very sure) |
| **NMS** | Non-Maximum Suppression — removes duplicate overlapping boxes |
| **COCO** | A dataset with 80 common object categories used to train YOLO |
| **Blob** | Pre-processed image fed into the neural network |

---

## 📁 Project Structure

```
yolo-object-detection/
│
├── 📄 yolo.py                       # Detect objects in a single IMAGE
├── 📄 yolo_video.py                 # Detect objects in a VIDEO FILE
├── 📄 real_time_object_detection.py # Detect objects via WEBCAM (live)
├── 📄 download_yolo_weights.py      # Auto-download YOLO model files
├── 📄 requirements.txt              # Python dependencies
│
├── 📁 yolo-coco/                    # YOLO model files (downloaded separately)
│   ├── yolov3.weights               # Pre-trained weights (~236 MB)
│   ├── yolov3.cfg                   # Network architecture config
│   └── coco.names                   # 80 class label names
│
├── 📁 images/                       # Put your test images here
│   └── baggage_claim.jpg            # (example image)
│
├── 📁 videos/                       # Put your test videos here
│   └── airport.mp4                  # (example video)
│
└── 📁 output/                       # Processed output videos saved here
    └── airport_output.avi
```

---

## ✅ Prerequisites

Before you begin, make sure you have:

- [ ] **Python 3.7 or higher** installed
- [ ] **pip** (Python package manager)
- [ ] **Internet connection** (to download model weights ~236 MB)
- [ ] A **webcam** (only for real-time mode)
- [ ] At least **4 GB RAM** (8 GB recommended)

### Check your Python version

```bash
python --version
# Should show: Python 3.7.x or higher
```

---

## 🚀 Step-by-Step Setup

### Step 1 — Clone this Repository

```bash
git clone https://github.com/KKRGENAI/yolo-object-detection.git
cd yolo-object-detection
```

### Step 2 — Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv yolo_env

# Activate it
# On Windows:
yolo_env\Scripts\activate

# On macOS/Linux:
source yolo_env/bin/activate
```

> **Why virtual environment?** It keeps this project's packages separate from your other Python projects — no conflicts!

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
| Package | Purpose |
|---------|---------|
| `numpy` | Numerical operations (array math) |
| `opencv-python` | Image/video processing + DNN module |
| `imutils` | Handy image utilities (resize, grab_contours, etc.) |

### Step 4 — Download YOLO Model Files

```bash
python download_yolo_weights.py
```

This will automatically download into the `yolo-coco/` folder:

| File | Size | Description |
|------|------|-------------|
| `yolov3.weights` | ~236 MB | Pre-trained neural network weights |
| `yolov3.cfg` | ~8 KB | Network architecture definition |
| `coco.names` | ~1 KB | 80 class label names |

> ⏳ The weights file is large (~236 MB). Wait for the download to complete before running detection.

### Step 5 — Add Test Images or Videos (Optional)

Place any `.jpg`, `.png` image in the `images/` folder, or any `.mp4` video in the `videos/` folder to test with your own data.

---

## ▶️ Running the Project

### Mode 1 — Image Detection

Detect objects in a **static image**:

```bash
python yolo.py --image images/baggage_claim.jpg --yolo yolo-coco
```

**Arguments explained:**

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--image` | ✅ Yes | — | Path to input image |
| `--yolo` | ✅ Yes | — | Path to yolo-coco folder |
| `--confidence` | ❌ No | `0.5` | Minimum confidence (0.0–1.0) |
| `--threshold` | ❌ No | `0.3` | NMS overlap threshold (0.0–1.0) |

**Example with custom confidence:**

```bash
python yolo.py --image images/my_photo.jpg --yolo yolo-coco --confidence 0.6
```

---

### Mode 2 — Video File Detection

Process a **pre-recorded video** and save output:

```bash
python yolo_video.py \
  --input videos/airport.mp4 \
  --output output/airport_output.avi \
  --yolo yolo-coco
```

**Arguments explained:**

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--input` | ✅ Yes | — | Path to input video |
| `--output` | ✅ Yes | — | Path to save output video |
| `--yolo` | ✅ Yes | — | Path to yolo-coco folder |
| `--confidence` | ❌ No | `0.5` | Minimum confidence |
| `--threshold` | ❌ No | `0.3` | NMS threshold |

> 💡 The processed video is saved to `output/` — no window appears during processing for speed.

---

### Mode 3 — Real-Time Webcam Detection

Detect objects **live** from your webcam:

```bash
python real_time_object_detection.py --yolo yolo-coco
```

- A window will open showing your webcam feed with bounding boxes
- Press **`q`** on your keyboard to quit

> 💡 **Tip:** If your webcam is not device 0, open `real_time_object_detection.py` and change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` or `cv2.VideoCapture(2)`.

---

## 🖼️ Expected Output Examples

### Image Detection Output

```
[INFO] Loaded 80 class labels
[INFO] Loading YOLO from disk...
[INFO] Running YOLO forward pass...
[INFO] YOLO took 0.357842 seconds

→ A window appears showing the image with coloured bounding boxes:

  ┌──────────────────────────────────────────┐
  │                                          │
  │  [person: 0.9821]  [backpack: 0.8734]    │
  │      ████               ████             │
  │      ████               ████             │
  │                                          │
  │  [suitcase: 0.9156]  [handbag: 0.7643]   │
  │        ████                ████          │
  └──────────────────────────────────────────┘
```

### Video Processing Output

```
[INFO] Loaded 80 class labels
[INFO] Loading YOLO from disk...
[INFO] 794 total frames in video
[INFO] Single frame took 0.3576 seconds
[INFO] Estimated total time: 283.9 seconds
[INFO] Cleaning up...

→ Saved to: output/airport_output.avi
```

### Terminal Output (Webcam Mode)

```
[INFO] Loading YOLO from disk...
[INFO] Starting video stream...

→ Live window opens. Detected objects:
  • car: 0.9123
  • person: 0.8876
  • traffic light: 0.7234

Press 'q' to quit.
```

### What the Bounding Boxes Look Like

```
Original Image                 After YOLO Detection
─────────────                  ─────────────────────
                               ┌─────────┐
  [photo of a                  │ car     │  ← Blue box
   street with                 │ 0.9123  │
   cars and                    └─────────┘
   people]
                               ┌───┐
                               │per│  ← Green box
                               │son│
                               │0.8│
                               └───┘
```

Each detected object gets:
- A **coloured rectangle** around it (unique colour per class)
- A **label** showing the class name and confidence score (e.g., `car: 0.9123`)

---

## 🔬 Understanding the Code

Here is what each main section of `yolo.py` does, explained simply:

```python
# STEP 1: Load 80 class names from coco.names
LABELS = open("yolo-coco/coco.names").read().strip().split("\n")
# Result: ["person", "bicycle", "car", ..., "toothbrush"]

# STEP 2: Assign a random colour to each class
COLORS = np.random.randint(0, 255, size=(80, 3), dtype="uint8")
# Each class gets a unique BGR colour

# STEP 3: Load the neural network
net = cv2.dnn.readNetFromDarknet("yolov3.cfg", "yolov3.weights")
# This loads the 248-layer deep neural network

# STEP 4: Convert image to blob (standardised format for the network)
blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True)
# 1/255.0 = normalise pixel values from [0,255] to [0,1]
# (416, 416) = resize image to 416×416 pixels (YOLO's expected input)

# STEP 5: Forward pass — run the image through the network
layerOutputs = net.forward(ln)
# This is where the magic happens — the network "looks" at the image

# STEP 6: Filter detections by confidence threshold
if confidence > 0.5:   # Only keep predictions the model is >50% sure about
    boxes.append(...)
    confidences.append(...)

# STEP 7: Non-Maximum Suppression — remove overlapping duplicate boxes
idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.3)
# Keeps only the BEST box when multiple boxes overlap the same object

# STEP 8: Draw results on image
cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
cv2.putText(image, "car: 0.91", (x, y-5), ...)
```

---

## 🏷️ COCO Dataset — 80 Object Classes

YOLO can detect these 80 categories out of the box:

| Category | Objects |
|----------|---------|
| **People** | person |
| **Vehicles** | bicycle, car, motorbike, aeroplane, bus, train, truck, boat |
| **Traffic** | traffic light, fire hydrant, stop sign, parking meter |
| **Animals** | bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe |
| **Outdoor** | bench, backpack, umbrella, handbag, tie, suitcase |
| **Sports** | frisbee, skis, snowboard, sports ball, kite, baseball bat, skateboard, surfboard |
| **Kitchen** | bottle, wine glass, cup, fork, knife, spoon, bowl |
| **Food** | banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake |
| **Furniture** | chair, sofa, potted plant, bed, dining table, toilet |
| **Electronics** | TV monitor, laptop, mouse, remote, keyboard, mobile phone |
| **Appliances** | microwave, oven, toaster, sink, refrigerator |
| **Indoor** | book, clock, vase, scissors, teddy bear, hair drier, toothbrush |

---

## 🛠️ Common Errors & Fixes

| Error Message | Cause | Fix |
|---------------|-------|-----|
| `FileNotFoundError: yolo-coco/yolov3.weights` | Weights not downloaded | Run `python download_yolo_weights.py` |
| `ModuleNotFoundError: No module named 'cv2'` | OpenCV not installed | Run `pip install opencv-python` |
| `ModuleNotFoundError: No module named 'imutils'` | imutils not installed | Run `pip install imutils` |
| `error: (-215) !_src.empty()` | Image path is wrong | Check `--image` path is correct |
| Window closes immediately | cv2.waitKey issue | Press any key while hovering the window |
| Webcam not opening | Wrong device index | Try `VideoCapture(1)` or `VideoCapture(2)` |
| Very slow on video | CPU only (no GPU) | Normal — CPU inference is slow. Use GPU if available |

---

## ⚠️ Limitations & Improvements

### Current Limitations

1. **Small objects** — YOLO struggles when objects are very small or far away
2. **Clustered objects** — Multiple objects in the same grid cell may only show one detection
3. **CPU speed** — Processing is slower without a GPU (~0.3–0.5 sec/frame on CPU)

### Why Does This Happen?

YOLO divides the image into an **S×S grid**. Each grid cell can only predict **one object class**. If two objects are very close together and fall in the same cell, only one is detected.

### Possible Improvements

| Approach | Speed | Accuracy | Best For |
|----------|-------|----------|---------|
| **YOLOv3** (this project) | Fast | Good | General real-time use |
| **YOLOv5 / YOLOv8** | Faster | Better | Modern applications |
| **SSD** | Medium | Medium | Mobile/edge devices |
| **Faster R-CNN** | Slow | Excellent | High-accuracy tasks |

---

## 🏢 About KKR GenAI Innovations

<div align="center">

**🚀 Empowering Tomorrow — Today**

</div>

[**KKR GenAI Innovations**](https://kkrgenaiinnovations.com/) is a global IT solutions provider specializing in **AI-driven innovation and digital transformation**. We combine design expertise, cutting-edge technology, and intelligent solutions to help businesses optimize operations and achieve sustainable growth.

### What We Do

| Service | Description |
|---------|-------------|
| 🤖 **AI Solutions** | Intelligent automation to enhance operational efficiency |
| 📊 **Data Analytics** | Actionable insights from data to drive strategic decisions |
| 💻 **Software Development** | Custom solutions aligned with business objectives |
| 🌐 **App & Web Development** | Scalable, user-focused digital platforms |
| ☁️ **Cloud Management** | Secure, flexible infrastructure solutions |
| 🎓 **AI Training Programs** | Specialized programs for IT professionals, non-IT staff, and children |

### Our Mission

> *"Future-proof businesses by delivering AI-powered solutions, cutting-edge digital technologies, and training programs that prepare professionals and learners for tomorrow's opportunities."*

### Connect With Us

<div align="center">

| Platform | Link |
|----------|------|
| 🌐 **Website** | [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com/) |
| 🐦 **Twitter / X** | [@kkr_genai_](https://x.com/kkr_genai_) |
| 📘 **Facebook** | [kkrgenaiinnovations](https://www.facebook.com/kkrgenaiinnovations) |
| 📸 **Instagram** | [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/) |
| 💼 **LinkedIn** | [KKR GenAI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/) |
| 💬 **WhatsApp** | [+1 470-861-6312](https://wa.me/14708616312) |

</div>

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<div align="center">

**Made with ❤️ for learners, by [KKR GenAI Innovations](https://kkrgenaiinnovations.com/)**

*Unlock the true potential of AI — one project at a time.*

⭐ **If this project helped you learn, please give it a star!** ⭐

</div>
