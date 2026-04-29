import os
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.utils import save_image


IMG_SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SKETCH_DIR = Path("data/Sketchy/sketches")
PHOTO_DIR = Path("data/Sketchy/photos")

CHECKPOINT_PATH = Path("checkpoints/local_demo/generator_epoch_10.pth")
OUTPUT_DIR = Path("outputs/local_inference")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class SimpleGenerator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.ReLU(True),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)


def find_example():
    categories = ["airplane", "bicycle", "cat", "chair", "dog"]

    for category in categories:
        sketch_folder = SKETCH_DIR / category
        photo_folder = PHOTO_DIR / category

        if not sketch_folder.exists() or not photo_folder.exists():
            continue

        for filename in os.listdir(sketch_folder):
            if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            sketch_path = sketch_folder / filename
            sketch_stem = Path(filename).stem
            image_id = sketch_stem.rsplit("-", 1)[0]

            possible_photos = [
                photo_folder / f"{image_id}.jpg",
                photo_folder / f"{image_id}.jpeg",
                photo_folder / f"{image_id}.png",
            ]

            for photo_path in possible_photos:
                if photo_path.exists():
                    return sketch_path, photo_path, category

    raise FileNotFoundError("No valid sketch-photo pair found.")


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    sketch_path, photo_path, category = find_example()

    print(f"Using category: {category}")
    print(f"Sketch: {sketch_path}")
    print(f"Reference photo: {photo_path}")

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    model = SimpleGenerator().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.eval()

    sketch_img = Image.open(sketch_path).convert("RGB")
    photo_img = Image.open(photo_path).convert("RGB")

    sketch_tensor = transform(sketch_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        generated = model(sketch_tensor)

    save_image((sketch_tensor.cpu() + 1) / 2, OUTPUT_DIR / "input_sketch.png")
    save_image((generated.cpu() + 1) / 2, OUTPUT_DIR / "generated_image.png")

    photo_tensor = transform(photo_img).unsqueeze(0)
    save_image((photo_tensor + 1) / 2, OUTPUT_DIR / "reference_photo.png")

    print("Inference completed.")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()