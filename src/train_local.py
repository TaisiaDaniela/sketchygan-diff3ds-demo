import os
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image


# =========================================================
# CONFIG
# =========================================================

ROOT_DIR = Path("data/Sketchy")
SKETCH_DIR = ROOT_DIR / "sketches"
PHOTO_DIR = ROOT_DIR / "photos"

CHECKPOINT_DIR = Path("checkpoints/local_demo")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
EPOCHS = 10
LR = 2e-4
IMG_SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# DATASET
# =========================================================

class SketchPhotoDataset(Dataset):
    def __init__(self, sketch_dir, photo_dir):
        self.sketch_dir = Path(sketch_dir)
        self.photo_dir = Path(photo_dir)

        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        self.samples = []

        for cls in os.listdir(self.sketch_dir):
            sketch_cls = self.sketch_dir / cls
            photo_cls = self.photo_dir / cls

            if not photo_cls.exists():
                continue

            for file in os.listdir(sketch_cls):
                if file.lower().endswith((".png", ".jpg", ".jpeg")):
                    sketch_path = sketch_cls / file
                    sketch_stem = Path(file).stem

                    # Sketchy sketches usually look like:
                    # n02834778_10158-1.png
                    # while photos look like:
                    # n02834778_10158.jpg
                    image_id = sketch_stem.rsplit("-", 1)[0]

                    possible_photo_paths = [
                        photo_cls / f"{image_id}.jpg",
                        photo_cls / f"{image_id}.jpeg",
                        photo_cls / f"{image_id}.png",
                    ]

                    for photo_path in possible_photo_paths:
                        if photo_path.exists():
                            self.samples.append((sketch_path, photo_path))
                            break

                            print(f"Total paired samples found: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sketch_path, photo_path = self.samples[idx]

        sketch = Image.open(sketch_path).convert("RGB")
        photo = Image.open(photo_path).convert("RGB")

        sketch = self.transform(sketch)
        photo = self.transform(photo)

        return sketch, photo


# =========================================================
# SIMPLE U-NET STYLE GENERATOR
# =========================================================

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


# =========================================================
# TRAIN
# =========================================================

def train():
    dataset = SketchPhotoDataset(SKETCH_DIR, PHOTO_DIR)

    if len(dataset) == 0:
        print("ERROR: No paired samples found.")
        print("Check data/Sketchy/photos and data/Sketchy/sketches")
        return

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    model = SimpleGenerator().to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.L1Loss()

    print(f"Training on: {DEVICE}")

    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        for i, (sketch, photo) in enumerate(loader):
            sketch = sketch.to(DEVICE)
            photo = photo.to(DEVICE)

            pred = model(sketch)
            loss = criterion(pred, photo)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if i % 20 == 0:
                print(
                    f"Epoch [{epoch+1}/{EPOCHS}] "
                    f"Step [{i}/{len(loader)}] "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = epoch_loss / len(loader)
        print(f"Epoch {epoch+1} finished | Avg Loss: {avg_loss:.4f}")

        ckpt_path = CHECKPOINT_DIR / f"generator_epoch_{epoch+1}.pth"
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

        with torch.no_grad():
            sample_out = model(sketch[:1])
            save_image(
                (sample_out + 1) / 2,
                CHECKPOINT_DIR / f"preview_epoch_{epoch+1}.png"
            )

    print("Training completed successfully.")


if __name__ == "__main__":
    train()