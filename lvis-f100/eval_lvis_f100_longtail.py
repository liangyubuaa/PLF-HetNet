import argparse
import json
from pathlib import Path

import numpy as np

if not hasattr(np, "float"):
    np.float = float

from lvis import LVIS, LVISEval, LVISResults


def load_mapping(path):
    rows = json.loads(Path(path).read_text())
    rows = sorted(rows, key=lambda row: (int(row["image_count"]), int(row["lvis_category_id"])))
    n = len(rows)
    tail_end = n // 3
    medium_end = n - n // 3
    groups = {
        "tail": rows[:tail_end],
        "medium": rows[tail_end:medium_end],
        "head": rows[medium_end:],
    }
    return rows, groups


def normalize_predictions(path, mapping, category_mode):
    predictions = json.loads(Path(path).read_text())
    category_ids = {int(row["lvis_category_id"]) for row in mapping}
    normalized = []
    for prediction in predictions:
        prediction = dict(prediction)
        category_id = int(prediction["category_id"])
        if category_mode == "original":
            mapped_category_id = category_id
        elif category_mode == "zero_based":
            mapped_category_id = int(mapping[category_id]["lvis_category_id"])
        elif category_mode == "one_based":
            mapped_category_id = int(mapping[category_id - 1]["lvis_category_id"])
        else:
            if category_id in category_ids:
                mapped_category_id = category_id
            elif 0 <= category_id < len(mapping):
                mapped_category_id = int(mapping[category_id]["lvis_category_id"])
            elif 1 <= category_id <= len(mapping):
                mapped_category_id = int(mapping[category_id - 1]["lvis_category_id"])
            else:
                raise ValueError(f"Cannot map category_id={category_id} in {path}")
        prediction["category_id"] = mapped_category_id
        prediction.pop("file_name", None)
        normalized.append(prediction)
    return normalized


def mean_valid(values):
    valid = values[values > -1]
    return float(np.mean(valid)) if len(valid) else -1.0


def evaluate(lvis_gt, predictions, category_ids, groups):
    lvis_dt = LVISResults(lvis_gt, predictions)
    evaluator = LVISEval(lvis_gt, lvis_dt, iou_type="bbox")
    evaluator.params.cat_ids = list(category_ids)
    evaluator.run()
    evaluator.summarize()
    category_index = {category_id: index for index, category_id in enumerate(evaluator.params.cat_ids)}
    area_index = evaluator.params.area_rng_lbl.index("all")
    precision = evaluator.eval["precision"][:, :, :, area_index]
    recall = evaluator.eval["recall"][:, :, area_index]
    iou50_index = int(np.where(evaluator.params.iou_thrs == 0.50)[0][0])
    iou75_index = int(np.where(evaluator.params.iou_thrs == 0.75)[0][0])
    result = {
        "overall": {
            "AP": float(evaluator.results["AP"]),
            "AP50": float(evaluator.results["AP50"]),
            "AP75": float(evaluator.results["AP75"]),
            "AR@300": float(evaluator.results["AR@300"]),
        }
    }
    for group_name, group_category_ids in groups.items():
        indices = [category_index[category_id] for category_id in group_category_ids]
        result[group_name] = {
            "AP": mean_valid(precision[:, :, indices]),
            "AP50": mean_valid(precision[iou50_index, :, indices]),
            "AP75": mean_valid(precision[iou75_index, :, indices]),
            "AR@300": mean_valid(recall[:, indices]),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--category-modes", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not (len(args.predictions) == len(args.names) == len(args.category_modes)):
        raise ValueError("predictions, names, and category-modes must have equal lengths")

    mapping, groups = load_mapping(args.mapping)
    lvis_gt = LVIS(args.annotation)
    group_ids = {
        name: [int(row["lvis_category_id"]) for row in rows]
        for name, rows in groups.items()
    }
    result = {
        "annotation": args.annotation,
        "mapping": args.mapping,
        "groups": {
            name: {
                "num_categories": len(rows),
                "category_ids": [int(row["lvis_category_id"]) for row in rows],
                "image_count_min": int(rows[0]["image_count"]),
                "image_count_max": int(rows[-1]["image_count"]),
            }
            for name, rows in groups.items()
        },
        "models": {},
    }
    all_ids = [int(row["lvis_category_id"]) for row in mapping]
    for name, prediction_path, category_mode in zip(args.names, args.predictions, args.category_modes):
        predictions = normalize_predictions(prediction_path, mapping, category_mode)
        metrics = evaluate(lvis_gt, predictions, all_ids, group_ids)
        result["models"][name] = {
            "prediction_path": prediction_path,
            "category_mode": category_mode,
            "num_predictions": len(predictions),
            **metrics,
        }
        print(name, json.dumps(result["models"][name], ensure_ascii=False))
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
