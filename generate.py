import torch
import os
from torchvision.utils import save_image
from diffusion.unet import UNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "global_model.pth"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

model = UNet().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

with torch.no_grad():
    for i in range(5):
        x = torch.randn(1, 1, 128, 128).to(DEVICE)
        for _ in range(10):
            x = x - model(x) * 0.1

        save_image(
            (x + 1) / 2,
            f"{OUTPUT_DIR}/synthetic_mri_{i}.png"
        )

print("synthetic MRI images saved in outputs/")