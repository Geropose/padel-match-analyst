"""Person detection and tracking on a video with Ultralytics YOLO + ByteTrack.

The only module that needs the ``video`` extra (``pip install -e ".[video]"``).
Ultralytics (AGPL-3.0, docs/DECISIONS.md D-01) and OpenCV are imported inside
:func:`track_video`, so importing this module costs nothing and CI never
installs them. Excluded from coverage for the same reason.

Usage follows the Ultralytics tracking docs (checked 2026-12-03): frames read
with OpenCV and passed one by one to ``model.track(frame, persist=True)``.
"""

from pathlib import Path

import pandas as pd

from padel_analyst.ingest.pipeline import PIXEL_COLUMNS

PERSON_CLASS = 0  # COCO "person"


def track_video(
    video_path: str | Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    model_name: str = "yolo26n.pt",
    tracker: str = "bytetrack.yaml",
    min_confidence: float = 0.25,
    device: str | None = None,
) -> tuple[pd.DataFrame, float]:
    """Track people in ``[start_s, end_s)`` seconds of the video.

    Returns detections with columns ``frame, t_s, track_id, u_px, v_px, conf``,
    where ``t_s`` counts from ``start_s`` and ``(u_px, v_px)`` is the bottom
    centre of the box (where the feet touch the floor), plus the fragment
    duration in seconds. Boxes without a track id are skipped.
    """
    # Optional dependencies (video extra), imported only when a video is processed.
    import cv2
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_s = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    end = total_s if end_s is None else min(end_s, total_s)
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)

    model = YOLO(model_name)
    rows: list[dict[str, float]] = []
    frame_index = 0
    while True:
        t = frame_index / fps
        if start_s + t >= end:
            break
        ok, frame = cap.read()
        if not ok:
            break
        result = model.track(
            frame,
            persist=True,
            tracker=tracker,
            classes=[PERSON_CLASS],
            conf=min_confidence,
            device=device,
            verbose=False,
        )[0]
        if result.boxes and result.boxes.is_track:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().tolist()
            confs = result.boxes.conf.cpu().numpy()
            for (x1, _y1, x2, y2), track_id, conf in zip(boxes, ids, confs, strict=True):
                rows.append(
                    {
                        "frame": frame_index,
                        "t_s": t,
                        "track_id": track_id,
                        "u_px": float((x1 + x2) / 2),
                        "v_px": float(y2),
                        "conf": float(conf),
                    }
                )
        frame_index += 1
    cap.release()
    return pd.DataFrame(rows, columns=list(PIXEL_COLUMNS)), frame_index / fps
