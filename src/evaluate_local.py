from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image

from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr


OUTPUT_DIR = Path("outputs/local_inference")
METRICS_PATH = Path("outputs/metrics_local.csv")


def load_image(path):
    img = Image.open(path).convert("RGB").resize((256, 256))
    return np.array(img).astype(np.float32) / 255.0


def main():
    generated_path = OUTPUT_DIR / "generated_image.png"
    reference_path = OUTPUT_DIR / "reference_photo.png"

    generated = load_image(generated_path)
    reference = load_image(reference_path)

    l1 = np.mean(np.abs(generated - reference))
    psnr_value = psnr(reference, generated, data_range=1.0)
    ssim_value = ssim(reference, generated, channel_axis=2, data_range=1.0)

    df = pd.DataFrame([{
        "L1": l1,
        "PSNR": psnr_value,
        "SSIM": ssim_value
    }])

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(METRICS_PATH, index=False)

    print(df)
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()