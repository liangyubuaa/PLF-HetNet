from __future__ import annotations
import json
from pathlib import Path

F100_ROOT = Path("<EXPERIMENT_ROOT>/datasets/lvis_frequent100_yolo_20260727")
F100_MAPPING_PATH = F100_ROOT / "mapping.json"
LVIS_F100_MAPPING = sorted(json.loads(F100_MAPPING_PATH.read_text()), key=lambda row: int(row["new_id"]))
LVIS_F100_CLASSES = [str(row["name"]) for row in LVIS_F100_MAPPING]
LVIS_F100_CATEGORY_IDS = [int(row["lvis_id"]) for row in LVIS_F100_MAPPING]
LVIS_F100_ID_BY_CATEGORY_ID = {category_id: new_id for new_id, category_id in enumerate(LVIS_F100_CATEGORY_IDS)}
NUM_CLASSES = len(LVIS_F100_CLASSES)
if NUM_CLASSES != 100 or list(range(NUM_CLASSES)) != [int(row["new_id"]) for row in LVIS_F100_MAPPING]:
    raise ValueError("Invalid LVIS-F100 mapping")
COCO_CLASSES = LVIS_F100_CLASSES
