"""Generic alias for YOLOv5 .pt detection to MOT-style TXT.

This keeps old bee commands working while exposing a neutral script name for
COCO/vehicle experiments.
"""

from detect_bee_pt_to_txt import main


if __name__ == "__main__":
    main()
