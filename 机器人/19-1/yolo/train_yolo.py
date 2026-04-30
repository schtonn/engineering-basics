from __future__ import annotations

import os

# Avoid the Intel OpenMP duplicate-runtime crash on Windows when PyTorch,
# OpenCV, and related libraries load their native dependencies together.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import random
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def build_dataset_files(root: Path, train_ratio: float = 0.8, seed: int = 42) -> Path:
	images_dir = root / "images"
	labels_dir = root / "labels"
	classes_file = root / "classes.txt"

	if not images_dir.exists() or not labels_dir.exists() or not classes_file.exists():
		raise FileNotFoundError("Missing images/ labels/ or classes.txt in my_data1")

	image_paths = sorted(
		[p for p in images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
	)
	if not image_paths:
		raise ValueError("No images found in images/")

	# Keep only images that have corresponding YOLO txt labels.
	valid_images = []
	for img in image_paths:
		if (labels_dir / f"{img.stem}.txt").exists():
			valid_images.append(img)

	if not valid_images:
		raise ValueError("No valid image-label pairs found")

	rng = random.Random(seed)
	rng.shuffle(valid_images)

	split_idx = max(1, int(len(valid_images) * train_ratio))
	split_idx = min(split_idx, len(valid_images) - 1)
	train_images = valid_images[:split_idx]
	val_images = valid_images[split_idx:]

	split_dir = root / "splits"
	split_dir.mkdir(parents=True, exist_ok=True)
	train_txt = split_dir / "train.txt"
	val_txt = split_dir / "val.txt"

	train_txt.write_text("\n".join(str(p.resolve()) for p in train_images), encoding="utf-8")
	val_txt.write_text("\n".join(str(p.resolve()) for p in val_images), encoding="utf-8")

	names = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
	if not names:
		raise ValueError("classes.txt is empty")

	data = {
		"path": str(root.resolve()),
		"train": str(train_txt.resolve()),
		"val": str(val_txt.resolve()),
		"names": {i: name for i, name in enumerate(names)},
	}
	data_yaml = root / "data.yaml"
	data_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

	print(f"Total images: {len(valid_images)}")
	print(f"Train/Val: {len(train_images)}/{len(val_images)}")
	print(f"Dataset yaml: {data_yaml}")
	return data_yaml


def main() -> None:
	root = Path(__file__).resolve().parent
	data_yaml = build_dataset_files(root)

	device = 0 if torch.cuda.is_available() else "cpu"
	model = YOLO("yolov11n.pt")

	results = model.train(
		data=str(data_yaml),
		epochs=100,
		imgsz=640,
		batch=16,
		workers=4,
		device=device,
		project=str(root / "runs"),
		name="yolov11n_my_data1",
		exist_ok=True,
	)

	best_pt = Path(results.save_dir) / "weights" / "best.pt"
	if not best_pt.exists():
		raise FileNotFoundError(f"Training finished but best.pt not found: {best_pt}")

	best_model = YOLO(str(best_pt))
	export_path = best_model.export(format="openvino", imgsz=640)

	print(f"Best model: {best_pt}")
	print(f"OpenVINO output: {export_path}")


if __name__ == "__main__":
	main()
