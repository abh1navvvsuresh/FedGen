import torch
from diffusion.train_local import train_local
from diffusion.sample import sample_images

# Select device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():

    print(f"[INFO] Using device: {DEVICE}")

    # -------- Train Local Diffusion Model --------
    model = train_local(
        data_path="data/raw/hospital1",
        device=DEVICE,
        epochs=5   
    )

    # -------- Save Model --------
    torch.save(model.state_dict(), "local_diffusion_model.pth")
    print("[INFO] Model saved as local_diffusion_model.pth")

    # -------- Generate MRI Output --------
    sample_images(
        model_path="local_diffusion_model.pth",
        device=DEVICE
    )

    print("[INFO] Demo completed successfully!")


# 🔴 IMPORTANT FOR WINDOWS (DO NOT REMOVE)
if __name__ == "__main__":
    main()