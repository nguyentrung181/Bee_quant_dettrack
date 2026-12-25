"""Generic alias for exporting YOLOv5 raw detection heads to ONNX.

The implementation is shared with the bee pipeline; paths are supplied by CLI.
"""

from export_bee_raw_heads import main


if __name__ == "__main__":
    main()
