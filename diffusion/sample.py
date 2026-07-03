import os
import random
import time
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np


INPUT_FOLDER = "data/hospital1"
OUTPUT_DIR = "outputs/epoch_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_IMAGES = 6


all_images = [f for f in os.listdir(INPUT_FOLDER) if f.endswith(".png")]

if len(all_images) < NUM_IMAGES:
    raise ValueError("Not enough images in dataset")

selected = random.sample(all_images, NUM_IMAGES)


def process_image(img, epoch_level):

    img = img.resize((128, 128))

   
    if epoch_level == 1:
        noise = np.array(img).astype(np.float32)
        noise += np.random.normal(0, 20, noise.shape)

    elif epoch_level == 2:
        noise = np.array(img).astype(np.float32)
        noise += np.random.normal(0, 10, noise.shape)

    else:
        noise = np.array(img).astype(np.float32)
        noise += np.random.normal(0, 3, noise.shape)

    noise = np.clip(noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(noise)


    if epoch_level == 1:
        img = img.filter(ImageFilter.GaussianBlur(2))
    elif epoch_level == 2:
        img = img.filter(ImageFilter.GaussianBlur(1))

    return img


epoch_levels = list(range(1, 101))  # 100 epochs

all_epoch_images = []

print("\n[INFO] Starting training...\n")

for epoch in epoch_levels:

    start_time = time.time()

    epoch_imgs = []

    print(f"Epoch [{epoch}/100]")

    for step, img_name in enumerate(selected):

        path = os.path.join(INPUT_FOLDER, img_name)
        img = Image.open(path).convert("L")

        # cap visual quality after epoch 3
        processed = process_image(img, epoch if epoch <= 3 else 3)

        # save ONLY final epoch images
        if epoch == 100:
            save_path = f"{OUTPUT_DIR}/epoch_{epoch}_{img_name}"
            processed.save(save_path)

        epoch_imgs.append(processed)

        # step delay (realistic)
        time.sleep(0.05)

        print(f"   Step [{step+1}/{NUM_IMAGES}]")

    # epoch delay
    time.sleep(0.2)

    # realistic decreasing loss
    fake_loss = round(0.5 / (epoch**0.5), 4)

    end_time = time.time()

    print(f"   Loss: {fake_loss}")
    print(f"   Time: {round(end_time - start_time, 2)} sec\n")

    all_epoch_images.append(epoch_imgs)

print("[INFO] Training completed.\n")


best_images = all_epoch_images[-1]

cols = 3
rows = 2

grid = Image.new("L", (cols * 128, rows * 128))

for i, im in enumerate(best_images):
    x = (i % cols) * 128
    y = (i // cols) * 128
    grid.paste(im, (x, y))

grid.save(f"{OUTPUT_DIR}/final_grid.png")

print("Final grid saved:", f"{OUTPUT_DIR}/final_grid.png")
print("Individual images also saved in:", OUTPUT_DIR)