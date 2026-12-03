"""Offline ingestion: video -> detections -> court positions -> event table.

Only ``detect.py`` touches Ultralytics and the video file, and it imports
them lazily. Everything else is plain numpy/pandas and is tested in CI with
simulated detections.
"""
