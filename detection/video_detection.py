"""Mode 2: full video processing, frame by frame, with ByteTrack IDs."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

import cv2

from analytics.statistics import build_summary
from detection.animal_classifier import SpeciesDatabase
from detection.drawing import draw_detections, draw_hud
from models.tracker import UniqueAnimalTracker


class VideoError(RuntimeError):
    pass


def reencode_h264(src: Path, dst: Path) -> bool:
    """Re-encode to browser-playable H.264 using the ffmpeg bundled with imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        flags = 0x08000000 if os.name == "nt" else 0
        subprocess.run([exe, "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart", str(dst)],
                       check=True, capture_output=True, creationflags=flags)
        return dst.exists() and dst.stat().st_size > 0
    except Exception:
        return False


def process_video(detector, db: SpeciesDatabase, input_path: str | Path, output_path: str | Path,
                  conf: float = 0.4, imgsz: int = 640, iou: float = 0.5, stride: int = 1,
                  min_hits: int = 3, tracker_cfg: str = "bytetrack.yaml", max_width: int = 1920,
                  progress_cb: Callable[[float, str], None] | None = None,
                  source_name: str = "video") -> dict:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise VideoError("The video could not be opened. The file may be corrupted or use an unsupported codec.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 1 <= fps <= 240 else 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        cap.release()
        raise VideoError("The video has invalid dimensions (corrupted file?).")
    scale = min(1.0, max_width / w)
    ow, oh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = output_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    if not writer.isOpened():
        cap.release()
        raise VideoError("Could not create the output video file.")

    detector.reset_tracker()
    tracker = UniqueAnimalTracker(min_hits)
    stride = max(1, int(stride))
    t0, idx, last_dets, timeline = time.time(), 0, [], []
    frame_confs = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = idx / fps
            if idx % stride == 0:
                last_dets = db.enrich(detector.track(frame, conf=conf, imgsz=imgsz, iou=iou, tracker=tracker_cfg))
                tracker.update(last_dets, ts)
                frame_confs.extend(d.confidence for d in last_dets)
                timeline.append({"t": round(ts, 2), "animals": len(last_dets),
                                 "carnivores": sum(d.diet == "carnivore" for d in last_dets)})
            vis = draw_detections(frame, last_dets)
            uc = tracker.unique_counts()
            carn_now = sum(d.diet == "carnivore" for d in last_dets)
            vis = draw_hud(vis, [f"Visible: {len(last_dets)}   Unique: {uc['total']}",
                                 f"CARNIVORES unique: {uc['carnivore']}  (visible: {carn_now})"], uc["carnivore"])
            if scale < 1.0:
                vis = cv2.resize(vis, (ow, oh), interpolation=cv2.INTER_AREA)
            writer.write(vis)
            idx += 1
            if progress_cb and (idx % 5 == 0 or idx == total):
                el = time.time() - t0
                frac = min(idx / total, 1.0) if total else 0.0
                eta = el / idx * (total - idx) if total and idx else 0
                progress_cb(frac, f"Frame {idx}/{total or '?'}  |  elapsed {el:0.0f}s  |  ETA {eta:0.0f}s")
    finally:
        cap.release()
        writer.release()
    if idx == 0:
        raw_path.unlink(missing_ok=True)
        raise VideoError("No frames could be read. The video appears to be corrupted.")

    if progress_cb:
        progress_cb(1.0, "Encoding preview video (H.264)...")
    encoded = reencode_h264(raw_path, output_path)
    if encoded:
        raw_path.unlink(missing_ok=True)
    else:
        shutil.move(str(raw_path), str(output_path))
    elapsed = time.time() - t0
    animals = tracker.animal_records()
    summary = build_summary("Video", source_name, animals, detector.label, elapsed, extra={
        "video_info": {"frames": idx, "fps": round(fps, 2), "duration_s": round(idx / fps, 2),
                       "resolution": f"{w}x{h}", "frame_stride": stride},
        "avg_confidence_all_detections": round(sum(frame_confs) / len(frame_confs), 4) if frame_confs else 0.0})
    summary["timeline"] = timeline[:: max(1, len(timeline) // 1500)]
    return {"output_path": output_path, "summary": summary, "timeline": timeline,
            "browser_playable": encoded, "frames": idx}
