import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F
from diffusion.pretrained_diffusion import load_pretrained_diffusion


class MRIDataset(Dataset):
    def __init__(self, root_dir, transform=None):

        self.images = []

        for root, _, files in os.walk(root_dir):
            for f in files:
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.images.append(os.path.join(root, f))

        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img = Image.open(self.images[idx]).convert("L")
        img = self.transform(img)

        return img


def train_local(data_path, device, epochs=5):

    model, noise_scheduler = load_pretrained_diffusion(device)

    dataset = MRIDataset(data_path)

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    model.train()

    for epoch in range(epochs):

        epoch_loss = 0

        for x in loader:

            x = x.to(device)

            noise = torch.randn_like(x)

            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (x.shape[0],),
                device=device
            ).long()

            noisy_x = noise_scheduler.add_noise(x, noise, timesteps)

            noise_pred = model(noisy_x, timesteps).sample

            loss = F.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"[Local Epoch {epoch+1}] Loss: {epoch_loss/len(loader):.4f}")

    torch.save(model.state_dict(), "local_diffusion_model.pth")

    print("[OK] Local diffusion model trained and saved.")

    return model