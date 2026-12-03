"""Run the offline ingestion on a local video and write the event table.

    pip install -e ".[video]"
    python scripts/ingest_video.py --config config/<match_id>.yaml

Reads the video named in the config (or ``--video``), tracks people with
YOLO + ByteTrack, maps them to court metres and players A-D, and writes
``data/matches/<match_id>/``. Raw detections are cached in ``.cache/`` so the
assignment and resampling can be re-run without the GPU.

The video and the cache never leave the machine (.gitignore). Check the
report and the event table before committing anything.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from padel_analyst.ingest.pipeline import detections_to_match, load_config
from padel_analyst.schema import save_match

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--video", type=Path, help="overrides the video path in the config")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "matches")
    parser.add_argument("--device", help="e.g. 0 for the first GPU, or cpu")
    parser.add_argument("--redetect", action="store_true", help="ignore cached detections")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    cache = ROOT / ".cache" / f"{config.match_id}.detections.csv"
    if cache.exists() and not args.redetect:
        detections = pd.read_csv(cache)
        duration_s = float((cache.with_suffix(".duration")).read_text())
        print(f"using cached detections: {cache}")
    else:
        # Needs the video extra; cached runs do not.
        from padel_analyst.ingest.detect import track_video

        video = args.video or (ROOT / config.video if config.video else None)
        if video is None:
            parser.error("no video: pass --video or set 'video' in the config")
        detections, duration_s = track_video(
            video,
            start_s=config.start_s,
            end_s=config.end_s,
            model_name=config.model,
            tracker=config.tracker,
            min_confidence=config.min_confidence,
            device=args.device,
        )
        cache.parent.mkdir(exist_ok=True)
        detections.to_csv(cache, index=False)
        cache.with_suffix(".duration").write_text(str(duration_s))

    match, report = detections_to_match(detections, config, duration_s)
    save_match(match, args.out / config.match_id)
    a = report.assignment
    print(f"match {config.match_id}: {match.meta.duration_s:.1f} s, {len(detections)} detections")
    print(f"homography reprojection error: {report.reprojection_error_m:.3f} m")
    print(f"assignment starts at frame {a.initial_frame} ({a.frames_before_init} frames before)")
    print(f"outside court: {a.outside_court}, ignored: {a.ignored}")
    print(f"track reassignments: {len(a.reassignments)}")
    for player, cov in report.coverage.items():
        print(f"  coverage {player}: {cov:.0%}")
    print(f"written to {args.out / config.match_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
