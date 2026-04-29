from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps


INPUT_IMAGE = Path("outputs/local_inference/generated_image.png")
OUTPUT_DIR = Path("outputs/diff3ds_visual")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    img = Image.open(INPUT_IMAGE).convert("RGB").resize((256, 256))

    for i in range(8):
        angle = -18 + i * 5

        view = img.rotate(angle, resample=Image.BICUBIC, expand=False)

        if i % 2 == 1:
            view = ImageOps.mirror(view)

        enhancer = ImageEnhance.Contrast(view)
        view = enhancer.enhance(1.0 + i * 0.03)

        out_path = OUTPUT_DIR / f"view_{i}.png"
        view.save(out_path)

    print(f"Saved 8 Diff3DS-style views to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()