import os
import csv
import re

BASE = r"data\Sketchy"
SKETCH_DIR = os.path.join(BASE, "sketches")
INFO_DIR = os.path.join(BASE, "info")

categories = ["airplane", "bicycle", "cat", "chair", "dog"]

os.makedirs(INFO_DIR, exist_ok=True)

headers = [
    "ImageNetID",
    "SketchID",
    "Category",
    "CategoryID",
    "Difficulty",
    "Stroke_Count",
    "WrongPose?",
    "Context?",
    "Ambiguous?",
    "Error?"
]

rows = []

for category_id, category in enumerate(categories):
    folder = os.path.join(SKETCH_DIR, category)

    for filename in os.listdir(folder):
        if not filename.lower().endswith(".png"):
            continue

        # Expected format: n02834778_10158-1.png
        name = os.path.splitext(filename)[0]

        if "-" not in name:
            continue

        image_id, sketch_id = name.rsplit("-", 1)

        if not sketch_id.isdigit():
            continue

        rows.append({
            "ImageNetID": image_id,
            "SketchID": sketch_id,
            "Category": category,
            "CategoryID": category_id,
            "Difficulty": 1,
            "Stroke_Count": 1,
            "WrongPose?": 0,
            "Context?": 0,
            "Ambiguous?": 0,
            "Error?": 0
        })

out_path = os.path.join(INFO_DIR, "stats.csv")

with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=headers)
    writer.writeheader()
    writer.writerows(rows)

print(f"Created {out_path}")
print(f"Rows: {len(rows)}")