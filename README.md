# 🐾 Animal Detection AI

**AI-powered wildlife detection, species classification and carnivore alert system.**
Detects and tracks multiple animals in **images, videos and a live webcam**, classifies each animal as
carnivore, herbivore or omnivore, draws **🟥 red boxes on carnivores** and **🟦 blue boxes on everything else**,
counts carnivores and raises a pop-up alert.

![Python](https://img.shields.io/badge/Python-3.10--3.12-blue)
![YOLO11](https://img.shields.io/badge/Model-YOLO11-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-green)
![Tests](https://img.shields.io/badge/tests-36%20passing-brightgreen)

---

## 📑 Table of contents
1. [Project overview](#1-project-overview)
2. [Key features](#2-key-features)
3. [How it works](#3-how-it-works)
4. [Technology stack](#4-technology-stack)
5. [Project structure](#5-project-structure)
6. [System requirements](#6-system-requirements)
7. [Installation (Windows 11 + VS Code)](#7-installation-windows-11--vs-code)
8. [Model status: fallback vs custom-trained](#8-model-status-fallback-vs-custom-trained)
9. [Dataset setup](#9-dataset-setup)
10. [Model training](#10-model-training)
11. [Running the application](#11-running-the-application)
12. [Using each detection mode](#12-using-each-detection-mode)
13. [Colour coding and label format](#13-colour-coding-and-label-format)
14. [Carnivore alert system](#14-carnivore-alert-system)
15. [Tracking and unique counting](#15-tracking-and-unique-counting)
16. [Species database](#16-species-database)
17. [Analytics, reports and history](#17-analytics-reports-and-history)
18. [Settings reference](#18-settings-reference)
19. [Testing](#19-testing)
20. [Troubleshooting](#20-troubleshooting)
21. [Limitations](#21-limitations)
22. [Future improvements](#22-future-improvements)
23. [Licences and acknowledgements](#23-licences-and-acknowledgements)
24. [Author](#24-author)

---

## 1. Project overview
This project is a complete wildlife-intelligence application built for an academic computer-vision task:

> *Train your own machine learning model to detect and classify animals in images or videos. The model must identify multiple animals in a single frame and distinguish between species. Carnivorous animals are highlighted in red and a pop-up shows the number of detected carnivores. The application needs a proper GUI with image and video support and a preview after detection.*

It goes further than the brief: it adds a live webcam mode, object tracking, a species database, analytics, an SQLite history and PDF/CSV/JSON reports.

## 2. Key features

| Area | What it does |
|---|---|
| 🖼️ **Image detection** | Drag-and-drop JPG / JPEG / PNG / WEBP. Original vs AI result side by side. Species-wise counts. Download the annotated PNG. |
| 🎞️ **Video detection** | MP4 / AVI / MOV / MKV. **Every frame** is processed. Tracking IDs, unique animal counts, timeline chart, carnivore appearance timestamps. Processed MP4 with preview and download. |
| 📷 **Live camera** | Real OpenCV webcam capture (no fake feed). Camera scan and selection, Start / Stop / Pause / Resume, adjustable confidence, FPS display, live counters. |
| 🚨 **Carnivore alerts** | Pop-up dialog for images and videos, banner + toast for live mode. Event-based with a cooldown, never one alert per frame. Shows "NO CARNIVORES DETECTED" when there are none. |
| 🧭 **Tracking** | ByteTrack IDs. Each animal is counted once, even if it stays in view for hundreds of frames. |
| 📚 **Species Explorer** | Searchable database with scientific name, diet, description and **whether the loaded model actually supports the species**. |
| 📊 **Analytics** | Plotly charts: species distribution, diet split, confidence histogram, carnivore statistics, video timeline. |
| 🗂️ **History** | SQLite storage of every analysis. Re-open old summaries, export, delete or clear. Uploaded media is never stored. |
| 📄 **Reports** | CSV, JSON and PDF for every result. |
| 🧠 **Training pipeline** | Dataset download, preparation, YOLO11 fine-tuning, evaluation and graphs, all inside the repo. |
| 🎨 **Interface** | Dark wildlife theme (forest green, charcoal, navy), stat cards, rounded panels and a sidebar with nine pages. |

## 3. How it works

```mermaid
flowchart LR
    A[Image / Video / Webcam] --> B[YOLO11 detector]
    B --> C[Species name<br/>from model class]
    C --> D[Diet lookup<br/>species_database.json]
    B --> E[ByteTrack IDs]
    E --> F[Unique animal counter]
    D --> G[Red / Blue box drawing]
    D --> H[Carnivore alert manager]
    F --> H
    G --> I[Preview + processed output]
    F --> J[(SQLite history)]
    J --> K[Charts + CSV / JSON / PDF]
```

The five components are deliberately separate:

1. **Detection**: YOLO11 returns bounding boxes and a species class (`models/detector.py`).
2. **Species classification**: the class predicted by the trained detector.
3. **Diet mapping**: looked up in `config/species_database.json`. The model never guesses the diet.
4. **Tracking**: ByteTrack IDs plus a "minimum hits" filter (`models/tracker.py`).
5. **Alerts**: cooldown-based carnivore notifications (`detection/carnivore_alert.py`).

## 4. Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.10 to 3.12 (3.11 recommended) |
| Object detection | YOLO11 (Ultralytics) |
| Deep learning | PyTorch |
| Image / video / camera | OpenCV |
| Tracking | ByteTrack (via Ultralytics, needs `lapx`) |
| GUI | Streamlit with extensive custom CSS |
| Charts | Plotly |
| Database | SQLite |
| Data | NumPy, Pandas |
| PDF reports | ReportLab |
| Video encoding for browser preview | imageio-ffmpeg (bundled ffmpeg, H.264) |
| Tests | pytest, Streamlit AppTest |

**Tested versions** (Python 3.12, Linux, CPU): ultralytics 8.4.234, torch 2.15.0, torchvision 0.29.2, streamlit 1.68.0, OpenCV 5.1.0, numpy 2.5.5, pandas 3.1.2, plotly 7.2.0, reportlab 5.1.3.
`requirements.txt` lists minimum versions.

## 5. Project structure

```
Animal_Detection_AI/
├── app.py                      # Streamlit entry point (sidebar + page routing)
├── requirements.txt            # runtime dependencies
├── requirements-train.txt      # extra package for dataset download (fiftyone)
├── requirements-dev.txt        # runtime + pytest
├── setup.bat / run.bat         # Windows one-click install and launch
├── pytest.ini
├── .streamlit/config.toml      # dark theme, 1 GB upload limit
│
├── config/
│   ├── settings.py             # paths, colours, defaults
│   └── species_database.json   # species -> scientific name, diet, description
│
├── models/
│   ├── detector.py             # YOLO wrapper (loaded once), fallback logic
│   ├── tracker.py              # unique-animal counting on top of ByteTrack IDs
│   ├── trainer.py              # train / evaluate / export artefacts
│   └── weights/                # best.pt goes here after training
│
├── detection/
│   ├── image_detection.py
│   ├── video_detection.py      # frame-by-frame processing + H.264 output
│   ├── live_detection.py       # webcam capture + live processor
│   ├── animal_classifier.py    # species -> diet mapping
│   ├── carnivore_alert.py      # alert text, HTML and cooldown manager
│   └── drawing.py              # red / blue boxes, labels, HUD
│
├── database/                   # SQLite schema + manager
├── analytics/                  # statistics + Plotly charts
├── reports/                    # CSV, JSON, PDF exporters
├── training/
│   ├── classes.py              # wanted Open Images classes
│   ├── download_dataset.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── dataset.yaml            # template, regenerated by prepare_dataset.py
│
├── ui/
│   ├── styles.css              # custom theme
│   ├── components.py           # cards, badges, alert dialog, downloads
│   ├── state.py                # cached model / DB / settings
│   └── pages/                  # dashboard, image, video, live, species,
│                               # analytics, history, model info, settings
├── tests/                      # 36 automated tests
├── assets/                     # logo, optional species photos
├── sample_data/                # put your own test media here
└── output/                     # processed images, videos, reports
```

## 6. System requirements
- Windows 11 (Linux and macOS also work with the manual install)
- Python 3.10, 3.11 or 3.12
- 8 GB RAM recommended
- About 3 GB free disk space
- Internet for the first install
- A webcam for live mode
- An NVIDIA GPU is optional for running, but strongly recommended for training

## 7. Installation (Windows 11 + VS Code)

**Easiest way.** Open the project folder in VS Code, then double-click `setup.bat` and later `run.bat`.

**Manual way.** In the VS Code terminal (PowerShell), run these one at a time:

```powershell
# 1. go to the project folder
cd "C:\path\to\Animal_Detection_AI"

# 2. create a virtual environment
py -3.11 -m venv .venv

# 3. allow scripts in this terminal window only
Set-ExecutionPolicy -Scope Process Bypass

# 4. activate it (the prompt should start with (.venv))
.\.venv\Scripts\Activate.ps1

# 5. install dependencies (about 1 GB)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 6. download the fallback model
python -c "from models.detector import ensure_fallback_weights; print(ensure_fallback_weights())"

# 7. start the app (opens http://localhost:8501)
streamlit run app.py
```

Next time you only need steps 1, 3, 4 and 7.

**NVIDIA GPU:** the default Windows PyTorch wheel is CPU-only. For GPU speed, install the CUDA build using the command from https://pytorch.org/get-started/locally/.

## 8. Model status: fallback vs custom-trained

The app looks for **`models/weights/best.pt`** first.

| Situation | What runs | What it can detect |
|---|---|---|
| `best.pt` exists | **Your custom-trained model** | Exactly the classes it was trained on |
| `best.pt` missing | **Fallback baseline**: generic COCO YOLO11n, clearly labelled in the app | Only bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe |

The fallback is **not** custom trained and cannot recognise lions, tigers, leopards and similar species. The sidebar badge, a banner on each detection page and the *Model Information* page always show which one is active.

> To detect tigers and lions you must train the model (sections 9 and 10).

## 9. Dataset setup

### Option A: Open Images V7 (automatic)
Images are licensed CC BY 2.0 and annotations CC BY 4.0 ([details](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)).

```powershell
python -m pip install -r requirements-train.txt
python training/download_dataset.py --per-class 300
python training/prepare_dataset.py
```

- `download_dataset.py` checks which of the wanted classes (`training/classes.py`) really exist in Open Images, downloads those and prints the missing ones. **Check that Lion and Tiger are in the printed list before training.**
- Open Images probably lacks some species (wolf, hyena, crocodile, buffalo, wild boar). For those, use Option B.

### Option B: any YOLO-format dataset
For example one exported from Roboflow Universe (check each dataset's licence). Use this layout:

```
my_dataset/
├── images/train   images/val   (images/test optional)
├── labels/train   labels/val   (labels/test optional)
└── data.yaml      # contains the class names
```

Then run:
```powershell
python training/prepare_dataset.py --source "C:\path\to\my_dataset"
```
This validates every label file, creates a test split if one is missing, warns about classes with zero boxes and writes `training/dataset.yaml`.

You can merge several datasets by combining their image/label folders and class lists before this step.

## 10. Model training

```powershell
# default: yolo11s, 50 epochs, 640 px
python training/train.py

# GPU example
python training/train.py --epochs 100 --batch 8 --device 0

# CPU-only, smaller and faster (weaker results)
python training/train.py --model yolo11n.pt --epochs 30 --batch 8 --device cpu

# re-evaluate at any time
python training/evaluate.py --split test
```

| Option | Meaning |
|---|---|
| `--model` | Pretrained base: `yolo11n/s/m/l/x.pt`. Bigger is more accurate but slower. |
| `--epochs` | Training rounds. More epochs usually help until results plateau. |
| `--batch` | Images per step. Lower it if you run out of memory. |
| `--device` | `cpu`, `0` for the first GPU, or empty for automatic. |
| `--patience` | Stop early if validation stops improving. |

**What you get after training**
- `models/weights/best.pt`: used by the app automatically
- `models/weights/training_results.json`: precision, recall, mAP50, mAP50-95 on the held-out **test** split
- `models/weights/training_artifacts/`: loss curves (`results.png`), PR curve and confusion matrix

These appear on the **Model Information** page. Restart the app or press *Settings → Reload model*.

If you train on new classes, add each one (name or alias) to `config/species_database.json`. Unmapped classes are drawn **grey** and are not counted as carnivores or herbivores.

### Your training results
> Fill this in after you train.

| Metric | Value |
|---|---|
| Base model | |
| Epochs | |
| Dataset size (train / val / test) | |
| Precision | |
| Recall | |
| mAP50 | |
| mAP50-95 | |

## 11. Running the application
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```
Or double-click `run.bat`. The app opens at **http://localhost:8501**.

## 12. Using each detection mode

### 🖼️ Image detection
1. Open **Image Detection**.
2. Drag and drop an image (or browse).
3. Optionally open *Detection settings* and adjust confidence and inference size.
4. Press **Analyse image**.
5. Left side: original. Right side: AI result with boxes.
6. If carnivores are found, a pop-up shows the count and species. The result page also shows the total animals, carnivores, herbivores, omnivores and a species-wise table.
7. Download the annotated PNG and the CSV / JSON / PDF reports.

### 🎞️ Video detection
1. Open **Video Detection** and upload a video. A preview of the original appears.
2. Choose confidence, inference size and *Analyse every Nth frame* (1 = every frame).
3. Press **Process complete video**. A progress bar shows frame count, elapsed time and ETA.
4. When it finishes, you get a processed video with playback controls, a download button and analytics:
   - unique animals and unique carnivores
   - species-wise counts
   - average confidence, processing duration
   - timeline chart of animals and carnivores per moment
   - carnivore appearance timestamps and first/last-seen time for every tracked animal

Every frame of the video is read and written to the output, even when you analyse every Nth frame for speed. Boxes are held between analysed frames.

### 📷 Live camera
1. Open **Live Camera**.
2. Press **Scan cameras** (optional) and pick a camera.
3. Adjust the confidence slider if needed.
4. Press **Start Camera**. You get a live preview with boxes, FPS and counters (visible now, carnivores visible, unique animals, unique carnivores).
5. **Pause / Resume** freezes the view while keeping tracking counts.
6. **Stop Camera** ends the session, saves it to history and offers reports.

If the camera fails, close other apps using it (Zoom, Teams) and allow desktop apps in *Windows Settings → Privacy & security → Camera*.

### 📚 Other pages
Dashboard, Species Explorer, Analytics & Reports, Detection History, Model Information and Settings.

## 13. Colour coding and label format

| Diet | Box colour |
|---|---|
| Carnivore | 🟥 **Red** |
| Herbivore | 🟦 **Blue** |
| Omnivore | 🟦 **Blue** |
| Species not in the database | ⬜ Grey (not counted) |

Only the individual animal's box is coloured, never the whole image. Labels follow this format (ID appears for video and live):

```
TIGER | 96.4% | ID: 03
DEER  | 93.2% | ID: 05
```

## 14. Carnivore alert system
- **Image / video:** a pop-up dialog appears after analysis if at least one carnivore was found.
- **Live:** an alert banner and a toast appear when a **new** carnivore is confirmed. A cooldown (default 8 seconds) prevents repeated alerts.
- **No carnivores:** the app shows `NO CARNIVORES DETECTED`. Herbivores and omnivores never trigger an alert.

Example:

```
⚠ CARNIVORE DETECTED!
4 Carnivorous Animals Identified
Detected species:
- 2 Tigers
- 1 Lion
- 1 Leopard
Mode: Image | 2026-12-13 20:15:42
```

## 15. Tracking and unique counting
- ByteTrack gives each animal an ID that persists across frames.
- A track only counts as a **unique animal** after it has been seen for a minimum number of frames (default 3). This removes one-frame false detections.
- If a track's predicted species changes, the species with the most votes wins.
- An animal that leaves and returns while still tracked keeps its ID and is not counted twice.
- The app clearly separates **currently visible** animals from **unique animals in the session**.

## 16. Species database
`config/species_database.json` holds about 40 species with common name, scientific name, diet, description, aliases and optional notes. Some choices to be aware of:

| Species | Classified as | Why |
|---|---|---|
| Fox | Carnivore | The project brief lists it as a carnivore. It is actually an opportunistic omnivore. Edit the JSON to change it. |
| Giant panda | Herbivore | Taxonomically a carnivoran, but eats almost only bamboo. |
| Generic "bear" | Omnivore | Most bears are omnivores. The generic COCO class cannot separate out polar bears. |
| Generic "bird" | Omnivore | Bird diets vary widely, so the generic class cannot determine the diet. |

The **Species Explorer** shows a species as supported **only** if the loaded model has a class that maps to it. To add a species: add an entry with its aliases, and make sure a model class name matches the name or an alias. You can add photos as `assets/species/<name>.jpg`.

## 17. Analytics, reports and history

**Charts (Plotly):** species distribution, dietary distribution, carnivores by species, confidence distribution, video timeline, detections per session.

**Reports** contain: project name, analysis date, mode, source, model, total animals, unique species, carnivore / herbivore / omnivore counts, species-wise statistics, average confidence, processing time and (for video) timestamps.

| Format | Use |
|---|---|
| CSV | Spreadsheets |
| JSON | Programs and further analysis |
| PDF | Printable report (includes the annotated image for image mode) |

**History (SQLite, `data/history.db`):** two tables, `sessions` and `detections`. Stored fields include session ID, timestamp, mode, species, diet, confidence, track ID, carnivore count and video timestamps. Uploaded images and videos are **not** stored; only results.

## 18. Settings reference
Saved in `data/settings.json`.

| Setting | Default | Meaning |
|---|---|---|
| Confidence threshold | 0.40 | Minimum detection confidence |
| NMS IoU | 0.50 | Overlap threshold for merging duplicate boxes |
| Inference size | 640 px | Larger is more accurate and slower |
| Analyse every Nth frame | 1 | Video speed vs accuracy |
| Min track hits | 3 | Frames before a track counts as a unique animal |
| Alert cooldown | 8 s | Minimum gap between alerts |
| Tracker | bytetrack.yaml | Or `botsort.yaml` |
| Max output video width | 1920 | Larger videos are scaled down |

## 19. Testing
```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
36 tests cover:
- species and diet mapping
- red / blue drawing and label format
- unique-animal tracking
- alert cooldown
- CSV / JSON / PDF reports
- SQLite history
- complete video and live pipelines (using a scripted detector)
- error handling for missing model, corrupted video and unavailable camera
- real-model tests (skipped automatically without weights or a sample photo)
- a smoke test that opens every app page

## 20. Troubleshooting

| Problem | Fix |
|---|---|
| `Python was not found` | Reinstall Python and tick *Add python.exe to PATH*, then reopen the terminal |
| `Activate.ps1` not recognised | The `.venv` folder was not created. Run `py -3.11 -m venv .venv` first |
| Scripts are disabled | Run `Set-ExecutionPolicy -Scope Process Bypass` |
| "Fallback model active" | Expected until you train (section 10) |
| Model download failed | Check your internet connection, or train your own model |
| Tracking error about `lap` | Run `python -m pip install lapx` |
| Video does not preview | AVI / MKV often cannot preview in browsers. Processing still works and the output is MP4 |
| Slow video | Lower the inference size, raise *every Nth frame*, or use a GPU build of PyTorch |
| Camera not found | Close other apps using it, allow desktop-app camera access in Windows, press *Scan cameras* |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| GitHub push rejects `.pt` files | Model files are git-ignored; share them via Google Drive or GitHub Releases |

## 21. Limitations
Please read these before relying on the results.

- **Model accuracy depends on your training.** Accuracy is unknown until training finishes; check the metrics on the *Model Information* page.
- The fallback model only knows 10 COCO animal classes.
- Diet labels are simplified (see section 16).
- Webcam mode needs real hardware. Its processing logic is tested with scripted frames, but the camera backend depends on your Windows drivers.
- Processing runs in the Streamlit script thread: a long video keeps the page busy with a progress bar, and changing a widget mid-run cancels it. One model instance is shared per server.
- Tracking can swap IDs when animals overlap heavily, so unique counts are estimates, not ground truth.
- CPU processing is slow on long or high-resolution video (roughly 5 to 15 frames per second for the small model at 480 px).
- No sample images or videos are bundled because licences were not verified.

## 22. Future improvements
- Custom model trained on a larger, cleaner wildlife dataset (camera-trap data)
- Re-identification to keep IDs when animals leave and return after a long time
- Background-thread processing with a cancel button
- Audio or SMS alert integration
- Support for RTSP / IP cameras and drone footage
- Docker image and cloud deployment
- Per-species confidence thresholds

## 23. Licences and acknowledgements
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) is licensed **AGPL-3.0**. If you distribute or host this project, you must comply with that licence.
- [Open Images V7](https://storage.googleapis.com/openimages/web/index.html): images CC BY 2.0, annotations CC BY 4.0. Credit the original photographers when you redistribute.
- ByteTrack (Zhang et al., 2022), PyTorch, OpenCV, Streamlit, Plotly, ReportLab.
- Check the licence of any other dataset you add.

Add a `LICENSE` file for your own code before sharing it publicly (for example MIT, keeping the AGPL note above in mind).

## 24. Author
**Pranav Ambre**
GitHub: [@ambrepranav03](https://github.com/ambrepranav03)

If this project helped you, consider giving the repository a ⭐.

