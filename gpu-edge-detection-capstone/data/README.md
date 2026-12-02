# data/

`sample_image.png` and `sample_video.avi` are **synthetic** test files drawn by
`src/edge_detection/sample_data.py` (gradients, shapes, text, a checkerboard and light noise).
They are created automatically by `setup.bat` (or `python -m edge_detection make-data`).

The reference repository uses the well-known "Lena" test photograph. It is not downloaded or
bundled here, so this project makes no claim about results on that image.

To use your own pictures or videos, pass them on the command line, e.g.

    .venv\Scripts\python -m edge_detection image --input C:\pics\photo.jpg --output results\images\photo_edges.png

Use ASCII-only folder names for **videos** (OpenCV's video reader can fail on other characters on Windows).
