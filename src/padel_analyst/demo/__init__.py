"""Web demo (docs/DECISIONS.md D-21, D-27 to D-30).

``limits`` and ``session`` are plain Python and fully tested without a browser;
``ui`` is the only module that imports gradio (``demo`` extra). Run locally with
``python -m padel_analyst.demo`` from the repository root.
"""
