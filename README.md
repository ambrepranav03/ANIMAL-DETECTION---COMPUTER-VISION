# Animal Detection AI

Detect multiple animals in **images, videos and a live webcam**, identify the species, classify each as
carnivore / herbivore / omnivore, draw **RED** boxes on carnivores and **BLUE** boxes on everything else,
count carnivores and raise a pop-up alert. Includes tracking (unique counts), a species database, analytics,
SQLite history, CSV/JSON/PDF reports and a full YOLO11 fine-tuning pipeline.

> **Honest status.** No custom model is trained inside this ZIP. Until you run the training pipeline
> (section 7) the app uses a clearly labelled **fallback** (generic COCO YOLO11n). The fallback knows only
> bird, cat, dog, horse, sheep, cow, elephant, bear, zebra and giraffe. It cannot recognise lions, tigers, leopards,
> etc. The app shows this warning on every page that runs detection. See [Limitations](#14-limitations).

---
## 1. Project overview
Pipeline: **Detector (YOLO11)** -> **species name (model class)** -> **diet lookup (`config/species_database.json`)**
-> **ByteTrack tracking + unique counting** -> **carnivore alert**. The species comes from the model; the diet
comes from the database, never from the model. A species counts as "supported" only if the loaded model has a class for it.

## 2. Features
| Area | What it does |
|---|---|
| Image | Drag-and-drop JPG/JPEG/PNG/WEBP, original vs result side by side, per-species counts, annotated PNG download |
| Video | MP4/AVI/MOV/MKV, every frame processed, ByteTrack IDs, unique counts, timeline, carnivore timestamps, H.264 output video with preview + download |
| Live camera | Real OpenCV webcam, camera scan/select, start/stop/pause, confidence slider, FPS, live counters, alert with cool-down |
| Alerts | Pop-up dialog (image/video), banner + toast (live). Event-based, never per frame. "NO CARNIVORES DETECTED" when none |
| Species Explorer | Searchable database with diet, scientific name, notes and **model support status** |
| Analytics | Plotly charts (species, diet, confidence, carnivores, video timeline), downloadable reports |
| History | SQLite sessions, open past summaries, export CSV, delete/clear. Uploaded media is never stored |
| Training | Open Images download, dataset prep, YOLO11 fine-tune, evaluation, graphs shown in-app |

Box label format: `TIGER | 96.4% | ID: 03` (ID only for video/live).

## 3. Technologies
Python, PyTorch, Ultralytics YOLO11 (+ByteTrack), OpenCV, Streamlit + custom CSS, Plotly, SQLite, NumPy/Pandas, ReportLab, imageio-ffmpeg (bundled ffmpeg for browser-playable video).

**Tested versions** (Python 3.12, Linux, CPU): ultralytics 8.4.234, torch 2.15.0, torchvision 0.29.2, streamlit 1.68.0,
OpenCV 5.1.0 (headless build), numpy 2.5.5, pandas 3.1.2, plotly 7.2.0, reportlab 5.1.3. `requirements.txt` lists minimums.

## 4. System requirements
Windows 11, Python 3.10-3.12 (3.11 recommended), 8 GB RAM, ~3 GB free disk, internet for setup. A webcam for live mode.
An NVIDIA GPU is optional but makes training practical (CPU training of a useful model takes many hours).

## 5. Installation (Windows 11 + VS Code)
1. Install Python 3.11 from python.org (tick **Add python.exe to PATH**). Unzip the project and open the folder in VS Code (*File > Open Folder*).
2. Double-click **`setup.bat`** (or in the VS Code terminal: `.\setup.bat`). It creates `.venv`, installs dependencies and downloads the fallback model.
3. Double-click **`run.bat`** (or `.\run.bat`). The browser opens at http://localhost:8501.

Manual alternative (VS Code terminal, PowerShell):
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install -r requirements.txt
streamlit run app.py
```
NVIDIA GPU: after installing, replace PyTorch with a CUDA build using the command from https://pytorch.org/get-started/locally/ (the default Windows pip wheel is CPU-only).

## 6. Dataset setup
**Option A: Open Images V7 (automatic).** Images CC BY 2.0, annotations CC BY 4.0
(https://storage.googleapis.com/openimages/web/factsfigures_v7.html).
```powershell
pip install -r requirements-train.txt
python training/download_dataset.py --per-class 300
python training/prepare_dataset.py
```
`download_dataset.py` checks which of the wanted classes (`training/classes.py`) really exist in Open Images,
downloads those and prints the missing ones. I could not run this download in my build environment, so **the script is untested against the live service**. If it fails, use Option B.
Open Images likely lacks some requested species (wolf, hyena, crocodile, buffalo, wild boar). The script reports what is missing.

**Option B: any YOLO-format dataset** (e.g. exported from Roboflow Universe, check each dataset's licence):
place it as `images/{train,val}` + `labels/{train,val}` with a `dataset.yaml`/`data.yaml` containing `names`, then
`python training/prepare_dataset.py --source "C:\path\to\dataset"`. It validates labels, creates a test split if missing and writes `training/dataset.yaml`.
You can merge several datasets by combining their folders and class lists first.

## 7. Model training
```powershell
python training/train.py                       # defaults: yolo11s, 50 epochs, 640 px
python training/train.py --epochs 100 --batch 8 --device 0      # GPU example
python training/evaluate.py --split test       # re-evaluate any time
```
Output: `models/weights/best.pt` (used automatically), `training_results.json` and graphs (loss curves, PR curve,
confusion matrix) in `models/weights/training_artifacts/`. Precision, recall, mAP50 and mAP50-95 are measured on the held-out **test** split and shown on the *Model Information* page.
Restart the app or press *Settings > Reload model*. If you add classes, add each to `config/species_database.json` (name or alias) so its diet is known; unmapped classes are drawn grey and not counted.

## 8. Running the app
`run.bat`, or `streamlit run app.py` with the venv active.

## 9. Image detection
*Image Detection* > drop an image > **Analyse image**. Left: original. Right: result. Carnivore alert pops up if any were found. Download the annotated PNG and reports below.

## 10. Video detection
*Video Detection* > drop a video (preview appears) > **Process complete video**. A progress bar shows frame/ETA. Every frame is read and written to the output.
"Analyse every Nth frame" (default 1 = all) can be raised to speed up CPU processing; boxes are held between analysed frames.
Unique animals are counted from ByteTrack IDs confirmed for at least 3 frames (Settings), so one animal is not counted every frame.
CPU speed is roughly 5-15 frames/s for yolo11n at 480 px; larger models are slower.

## 11. Live camera
*Live Camera* > **Scan cameras** (optional) > pick camera > **Start Camera**. **Stop Camera** ends and saves the session; **Pause/Resume** keeps tracking counts.
If it fails: close Zoom/Teams/other apps using the camera, and enable *Settings > Privacy & security > Camera > Let desktop apps access your camera*.

## 12. Reports
Every result page has **CSV / JSON / PDF** buttons (also under *Analytics & Reports* and *Detection History*). Files from images/videos are also saved in `output/`.

## 13. Troubleshooting
| Problem | Fix |
|---|---|
| `Python was not found` | Reinstall Python with *Add to PATH*, reopen the terminal |
| Install fails / slow | Check internet; rerun `setup.bat` (pip resumes) |
| "Fallback model active" | Expected until you train (section 7) |
| Model download failed | Connect to the internet or train your own; the app shows *Model not available* instead of crashing |
| Video won't preview | AVI/MKV often can't preview in browsers; processing still works and the output is MP4 |
| Slow video | Use a smaller inference size, raise "every Nth frame", or use a GPU build of PyTorch |
| Port busy | `streamlit run app.py --server.port 8502` |
| Run tests | `pip install -r requirements-dev.txt` then `python -m pytest -q` |

## 14. Limitations
- **No custom weights are included.** Training was not performed for this deliverable; the training pipeline was only smoke-tested on a throwaway dataset (1 epoch, 15 images) to prove the scripts execute. Real accuracy is unknown until you train.
- Fallback model: 10 COCO classes only. "Bear" is treated as omnivore (polar bears are carnivores but the generic class cannot tell); "bird" diet is ambiguous.
- Diet labels are simplified (fox is classed carnivore per the project brief although it is an opportunistic omnivore; edit the JSON to change).
- Webcam mode needs real hardware and **was not tested on a physical webcam**; only the processing logic was tested with scripted frames. Windows `.bat` scripts and the Windows camera backend were **not run on Windows** in my environment.
- The UI was exercised with Streamlit's automated test runner (all pages render, no exceptions) but **not inspected visually in a browser**; expect some CSS polish to be needed.
- Processing runs in the Streamlit script thread: a long video keeps the page busy with a live progress bar, and changing a widget mid-run cancels it. Streamlit allows one shared model instance per server.
- The tracker can still swap IDs when animals overlap heavily; unique counts are estimates, not ground truth.
- No sample images/videos are bundled (licensing not verified).
- The Open Images download script is untested against the live service.

## Project layout
`app.py` entry | `config/` settings + species DB | `models/` detector, tracker, trainer | `detection/` image, video, live, classifier, alerts, drawing | `database/` SQLite | `analytics/` stats + charts | `reports/` CSV/JSON/PDF | `training/` dataset + train scripts | `ui/` CSS, components, pages | `tests/` pytest suite | `output/` results | `data/` history DB + settings.

## Tests
`python -m pytest -q` runs 36 tests: species mapping, DB, drawing colours, tracker, alert cool-down, reports, full video + live pipelines (scripted detector), real-model tests (auto-skipped without weights/sample photo), and a smoke test that opens every app page.
#   A N I M A L - D E T E C T I O N - - - C V - P R O J E C T  
 