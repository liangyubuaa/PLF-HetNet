import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

TRAIN_JSON = Path('<LVIS_TRAIN_ANNOTATIONS>')
VAL_JSON = Path('<LVIS_VAL_ANNOTATIONS>')
COCO_TRAIN = Path('<COCO_TRAIN_IMAGES>')
COCO_VAL = Path('<COCO_VAL_IMAGES>')
TARGET = Path('<LVIS_F100_OUTPUT>')
HANDOFF = Path('<LVIS_F100_HANDOFF_FILE>')
SCRIPT = Path(__file__).resolve()
BINS = [
    (101, 200, 15), (201, 400, 25), (401, 700, 25),
    (701, 1100, 20), (1101, 1600, 10), (1601, 2000, 5),
]
EXPECTED = {
    'train': {'images': 44768, 'annotations': 197331},
    'val': {'images': 8906, 'annotations': 38472},
}


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    print(f'Loading {path} ...', flush=True)
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def select_categories(categories):
    frequent = [cat for cat in categories if cat.get('frequency') == 'f']
    if len(frequent) != 405:
        raise RuntimeError(f'Expected 405 frequent categories, got {len(frequent)}')
    selected = []
    bin_stats = []
    for low, high, count in BINS:
        candidates = [cat for cat in frequent if low <= cat['image_count'] <= high]
        midpoint = (low + high) / 2.0
        candidates.sort(key=lambda cat: (
            abs(cat['image_count'] - midpoint),
            -cat['instance_count'],
            cat['name'],
        ))
        chosen = candidates[:count]
        selected.extend(chosen)
        bin_stats.append({
            'range': f'{low}-{high}', 'midpoint': midpoint,
            'candidate_count': len(candidates), 'selected_count': len(chosen),
        })

    selected.sort(key=lambda cat: cat['image_count'])
    if len(selected) != 100 or len({cat['id'] for cat in selected}) != 100:
        raise RuntimeError('Category selection did not produce 100 unique categories')
    return selected, bin_stats


def parse_handoff_mapping(path):
    text = path.read_text(encoding='utf-8')
    start = text.index('## 4. 完整 100 类映射')
    end = text.index('## 5.', start)
    rows = []
    pattern = re.compile(
        r'^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(.*?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|$'
    )
    for line in text[start:end].splitlines():
        match = pattern.match(line)
        if match:
            rows.append((
                int(match.group(1)), int(match.group(2)), match.group(3),
                int(match.group(4)), int(match.group(5)),
            ))
    if len(rows) != 100 or [row[0] for row in rows] != list(range(100)):
        raise RuntimeError(f'Could not parse the 100-row handoff mapping: got {len(rows)} rows')
    return rows


def origin_and_filename(image):
    url = image.get('coco_url', '')
    filename = image.get('file_name') or url.rsplit('/', 1)[-1]
    if not filename:
        filename = f"{image['id']:012d}.jpg"
    if '/train2017/' in url:
        return 'train2017', filename
    if '/val2017/' in url:
        return 'val2017', filename
    raise RuntimeError(f"Image {image['id']} has an unknown COCO source: {url!r}")


def filter_split(data, selected_ids):
    annotations = [ann for ann in data['annotations'] if ann['category_id'] in selected_ids]
    kept_image_ids = {ann['image_id'] for ann in annotations}
    images = []
    for source_image in data['images']:
        if source_image['id'] not in kept_image_ids:
            continue
        image = dict(source_image)
        for field in ('neg_category_ids', 'not_exhaustive_category_ids'):
            if field in image:
                image[field] = [cat_id for cat_id in image[field] if cat_id in selected_ids]
        images.append(image)
    categories = [cat for cat in data['categories'] if cat['id'] in selected_ids]
    output = {
        key: value for key, value in data.items()
        if key not in ('images', 'annotations', 'categories')
    }
    output.update({'images': images, 'annotations': annotations, 'categories': categories})
    return output


def validate_prebuild(split, filtered, expected):
    image_ids = {image['id'] for image in filtered['images']}
    if len(image_ids) != len(filtered['images']):
        raise RuntimeError(f'{split}: duplicate image IDs')
    if len(filtered['images']) != expected['images']:
        raise RuntimeError(f"{split}: expected {expected['images']} images, got {len(filtered['images'])}")
    if len(filtered['annotations']) != expected['annotations']:
        raise RuntimeError(
            f"{split}: expected {expected['annotations']} annotations, got {len(filtered['annotations'])}"
        )
    if any(ann['image_id'] not in image_ids for ann in filtered['annotations']):
        raise RuntimeError(f'{split}: annotation points to an excluded image')


def write_json(path, value, pretty=False):
    with open(path, 'w', encoding='utf-8') as handle:
        if pretty:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
        else:
            json.dump(value, handle, ensure_ascii=False, separators=(',', ':'))


def write_labels_and_split(split, filtered, id_to_new, stage, final_root):
    anns_by_image = {}
    for ann in filtered['annotations']:
        anns_by_image.setdefault(ann['image_id'], []).append(ann)
    split_lines = []
    origins = Counter()
    label_files = 0
    label_lines = 0
    seen_label_paths = set()
    for image in filtered['images']:
        origin, filename = origin_and_filename(image)
        origins[origin] += 1
        source_root = COCO_TRAIN if origin == 'train2017' else COCO_VAL
        source_image = source_root / filename
        if not source_image.is_file():
            raise RuntimeError(f'{split}: missing source image {source_image}')
        final_image = final_root / 'images' / origin / filename
        split_lines.append(str(final_image))
        label_rel = Path(origin) / (Path(filename).stem + '.txt')
        if label_rel in seen_label_paths:
            raise RuntimeError(f'{split}: duplicate label path {label_rel}')
        seen_label_paths.add(label_rel)
        label_path = stage / 'labels' / label_rel
        width = float(image['width'])
        height = float(image['height'])
        if width <= 0 or height <= 0:
            raise RuntimeError(f"{split}: invalid image dimensions for {image['id']}")
        rows = []
        for ann in anns_by_image.get(image['id'], []):
            x, y, box_w, box_h = map(float, ann['bbox'])
            x1 = max(0.0, min(width, x))
            y1 = max(0.0, min(height, y))
            x2 = max(0.0, min(width, x + box_w))
            y2 = max(0.0, min(height, y + box_h))
            clipped_w = x2 - x1
            clipped_h = y2 - y1
            if clipped_w <= 0 or clipped_h <= 0:
                raise RuntimeError(f"{split}: non-positive clipped bbox in annotation {ann['id']}")
            values = (
                (x1 + x2) / (2.0 * width), (y1 + y2) / (2.0 * height),
                clipped_w / width, clipped_h / height,
            )
            if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
                raise RuntimeError(f"{split}: invalid normalized bbox in annotation {ann['id']}")
            rows.append(
                f"{id_to_new[ann['category_id']]} "
                + ' '.join(f'{value:.8f}' for value in values)
            )
        if not rows:
            raise RuntimeError(f"{split}: selected image {image['id']} has no labels")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        with open(label_path, 'x', encoding='ascii') as handle:
            handle.write('\n'.join(rows) + '\n')
        label_files += 1
        label_lines += len(rows)
    split_path = stage / f'{split}.txt'
    with open(split_path, 'x', encoding='utf-8') as handle:
        handle.write('\n'.join(split_lines) + '\n')
    return {
        'images': len(split_lines), 'annotations': label_lines,
        'label_files': label_files, 'origins': dict(origins),
    }


def verify_written(stage, filtered_by_split, id_to_new):
    report = {}
    split_image_ids = {}
    for split, filtered in filtered_by_split.items():
        split_path = stage / f'{split}.txt'
        lines = split_path.read_text(encoding='utf-8').splitlines()
        if len(lines) != len(set(lines)):
            raise RuntimeError(f'{split}: duplicate split paths')
        label_count = 0
        row_count = 0
        classes = set()
        for image, image_path in zip(filtered['images'], lines):
            origin, filename = origin_and_filename(image)
            expected_suffix = f'/images/{origin}/{filename}'
            if not image_path.endswith(expected_suffix):
                raise RuntimeError(f'{split}: split path does not match metadata: {image_path}')
            label_path = stage / 'labels' / origin / (Path(filename).stem + '.txt')
            if not label_path.is_file() or label_path.stat().st_size == 0:
                raise RuntimeError(f'{split}: missing or empty label {label_path}')
            label_count += 1
            for line in label_path.read_text(encoding='ascii').splitlines():
                parts = line.split()
                if len(parts) != 5:
                    raise RuntimeError(f'{split}: malformed label line in {label_path}')
                class_id = int(parts[0])
                coords = [float(value) for value in parts[1:]]
                if class_id not in id_to_new.values():
                    raise RuntimeError(f'{split}: invalid class ID {class_id}')
                if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coords):
                    raise RuntimeError(f'{split}: invalid coordinates in {label_path}')
                classes.add(class_id)
                row_count += 1
        if label_count != EXPECTED[split]['images'] or row_count != EXPECTED[split]['annotations']:
            raise RuntimeError(f'{split}: written label totals do not match expectations')
        if classes != set(range(100)):
            raise RuntimeError(f'{split}: labels do not cover all 100 classes')
        split_image_ids[split] = {image['id'] for image in filtered['images']}
        report[split] = {
            'split_lines': len(lines), 'unique_split_lines': len(set(lines)),
            'label_files': label_count, 'label_lines': row_count,
            'class_id_min': min(classes), 'class_id_max': max(classes),
            'class_ids_complete_0_99': classes == set(range(100)),
        }
    overlap = split_image_ids['train'] & split_image_ids['val']
    if overlap:
        raise RuntimeError(f'train/val image ID overlap: {len(overlap)}')
    report['train_val_image_id_overlap'] = 0
    return report


def main():
    for path in (TRAIN_JSON, VAL_JSON, COCO_TRAIN, COCO_VAL, HANDOFF):
        if not path.exists():
            raise FileNotFoundError(path)
    if TARGET.exists() or TARGET.is_symlink():
        raise FileExistsError(f'Refusing to overwrite existing target: {TARGET}')
    train_data = load_json(TRAIN_JSON)
    selected, bin_stats = select_categories(train_data['categories'])
    mapping = []
    for new_id, category in enumerate(selected):
        bin_name = next(
            f'{low}-{high}' for low, high, _ in BINS
            if low <= category['image_count'] <= high
        )
        mapping.append({
            'new_id': new_id, 'lvis_id': category['id'], 'name': category['name'],
            'frequency': category['frequency'], 'image_count': category['image_count'],
            'instance_count': category['instance_count'], 'bin': bin_name,
        })
    handoff_rows = parse_handoff_mapping(HANDOFF)
    computed_rows = [
        (row['new_id'], row['lvis_id'], row['name'], row['image_count'], row['instance_count'])
        for row in mapping
    ]
    if computed_rows != handoff_rows:
        for computed, documented in zip(computed_rows, handoff_rows):
            if computed != documented:
                raise RuntimeError(f'Mapping mismatch: computed={computed}, handoff={documented}')
        raise RuntimeError('Computed mapping differs from handoff mapping')
    print('Category mapping exactly matches all 100 handoff rows.', flush=True)
    selected_ids = {row['lvis_id'] for row in mapping}
    id_to_new = {row['lvis_id']: row['new_id'] for row in mapping}
    filtered_train = filter_split(train_data, selected_ids)
    validate_prebuild('train', filtered_train, EXPECTED['train'])
    val_data = load_json(VAL_JSON)
    filtered_val = filter_split(val_data, selected_ids)
    validate_prebuild('val', filtered_val, EXPECTED['val'])
    if {im['id'] for im in filtered_train['images']} & {im['id'] for im in filtered_val['images']}:
        raise RuntimeError('train and val image IDs overlap')
    print('Prebuild counts and split disjointness are exact.', flush=True)
    origin_counts = {}
    for split, filtered in (('train', filtered_train), ('val', filtered_val)):
        counts = Counter()
        for image in filtered['images']:
            origin, filename = origin_and_filename(image)
            counts[origin] += 1
            root = COCO_TRAIN if origin == 'train2017' else COCO_VAL
            if not (root / filename).is_file():
                raise FileNotFoundError(root / filename)
        origin_counts[split] = dict(counts)
    print(f'All source images exist: {origin_counts}', flush=True)
    source_hashes = {
        'lvis_v1_train.json': sha256_file(TRAIN_JSON),
        'lvis_v1_val.json': sha256_file(VAL_JSON),
    }
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    stage = TARGET.with_name(TARGET.name + f'.building_{stamp}')
    if stage.exists():
        raise FileExistsError(stage)
    (stage / 'images').mkdir(parents=True)
    (stage / 'labels' / 'train2017').mkdir(parents=True)
    (stage / 'labels' / 'val2017').mkdir(parents=True)
    (stage / 'annotations').mkdir(parents=True)
    os.symlink(COCO_TRAIN, stage / 'images' / 'train2017', target_is_directory=True)
    os.symlink(COCO_VAL, stage / 'images' / 'val2017', target_is_directory=True)
    mapping_json = stage / 'mapping.json'
    mapping_csv = stage / 'mapping.csv'
    write_json(mapping_json, mapping, pretty=True)
    with open(mapping_csv, 'x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mapping[0]))
        writer.writeheader()
        writer.writerows(mapping)
    os.symlink('mapping.json', stage / 'lvis_frequent100_class_mapping.json')
    train_gt = stage / 'annotations' / 'lvis_frequent100_train.json'
    val_gt = stage / 'annotations' / 'lvis_frequent100_val.json'
    write_json(train_gt, filtered_train)
    write_json(val_gt, filtered_val)
    build_counts = {
        'train': write_labels_and_split('train', filtered_train, id_to_new, stage, TARGET),
        'val': write_labels_and_split('val', filtered_val, id_to_new, stage, TARGET),
    }
    yaml_lines = [f'path: {TARGET}', 'train: train.txt', 'val: val.txt', 'names:']
    yaml_lines.extend(
        f"  {row['new_id']}: {json.dumps(row['name'], ensure_ascii=False)}"
        for row in mapping
    )
    (stage / 'dataset.yaml').write_text('\n'.join(yaml_lines) + '\n', encoding='utf-8')
    verification = verify_written(
        stage, {'train': filtered_train, 'val': filtered_val}, id_to_new
    )
    if not (stage / 'images' / 'train2017').is_symlink():
        raise RuntimeError('images/train2017 is not a symbolic link')
    if not (stage / 'images' / 'val2017').is_symlink():
        raise RuntimeError('images/val2017 is not a symbolic link')
    if (stage / 'images' / 'train2017').resolve() != COCO_TRAIN.resolve():
        raise RuntimeError('train2017 symlink resolves to the wrong location')
    if (stage / 'images' / 'val2017').resolve() != COCO_VAL.resolve():
        raise RuntimeError('val2017 symlink resolves to the wrong location')
    artifact_hashes = {
        'mapping.json': sha256_file(mapping_json),
        'mapping.csv': sha256_file(mapping_csv),
        'train.txt': sha256_file(stage / 'train.txt'),
        'val.txt': sha256_file(stage / 'val.txt'),
        'dataset.yaml': sha256_file(stage / 'dataset.yaml'),
        'annotations/lvis_frequent100_train.json': sha256_file(train_gt),
        'annotations/lvis_frequent100_val.json': sha256_file(val_gt),
    }
    summary = {
        'dataset': 'LVIS-F100',
        'definition': '100 deterministic LVIS v1 frequent categories selected across six train image_count bins',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'target': str(TARGET),
        'generator': {'path': str(SCRIPT), 'sha256': sha256_file(SCRIPT)},
        'sources': {
            'annotations': {'train': str(TRAIN_JSON), 'val': str(VAL_JSON)},
            'annotation_sha256': source_hashes,
            'images': {'train2017': str(COCO_TRAIN), 'val2017': str(COCO_VAL)},
        },
        'category_count': len(mapping),
        'new_ids_complete_0_99': [row['new_id'] for row in mapping] == list(range(100)),
        'handoff_mapping_exact_match': True,
        'bins': bin_stats,
        'splits': build_counts,
        'verification': verification,
        'image_symlinks': {
            'images/train2017': str((stage / 'images' / 'train2017').resolve()),
            'images/val2017': str((stage / 'images' / 'val2017').resolve()),
        },
        'artifact_sha256': artifact_hashes,
    }
    write_json(stage / 'summary.json', summary, pretty=True)
    if TARGET.exists() or TARGET.is_symlink():
        raise FileExistsError(f'Target appeared during build; staging retained at {stage}')
    os.rename(stage, TARGET)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f'BUILD_COMPLETE {TARGET}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'BUILD_FAILED: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise
