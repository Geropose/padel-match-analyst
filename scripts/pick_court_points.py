"""Click known floor points on a video frame and print them for the ingest config.

    pip install -e ".[video]"
    python scripts/pick_court_points.py path/to/video.mp4 --at-s 120

Click at least 4 floor points whose court position you know (no three on one
line), for example where each service line meets the side glass. Press any
key to finish. The script prints a ``court_points`` YAML block with the pixel
coordinates filled in; write the matching court metres by hand.

Court coordinates (metres): x across 0-10, y along 0-20, net at y = 10,
service lines at y = 3.05 and y = 16.95.
"""

import argparse
import sys

COMMON_POINTS = """\
# Common choices (court metres):
#   near service line x side walls: [0.0, 3.05] and [10.0, 3.05]
#   far service line x side walls:  [0.0, 16.95] and [10.0, 16.95]
#   centre service line x service lines: [5.0, 3.05] and [5.0, 16.95]
"""


def main(argv: list[str] | None = None) -> int:
    import cv2  # needs the video extra

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--at-s", type=float, default=60.0, help="frame time in seconds")
    args = parser.parse_args(argv)

    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, args.at_s * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        parser.error(f"cannot read a frame at {args.at_s} s")

    clicks: list[tuple[int, int]] = []

    def on_click(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))
            cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(frame, str(len(clicks)), (x + 8, y - 8), 0, 0.8, (0, 0, 255), 2)
            cv2.imshow("court points", frame)

    cv2.namedWindow("court points", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("court points", on_click)
    cv2.imshow("court points", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print(COMMON_POINTS + "court_points:")
    for i, (u, v) in enumerate(clicks, start=1):
        print(f"  - {{image: [{u}, {v}], court: [X, Y]}}  # point {i}")
    return 0 if len(clicks) >= 4 else 1


if __name__ == "__main__":
    sys.exit(main())
