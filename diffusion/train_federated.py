import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

from diffusion.mri_dataset import MRIDataset


def train_one_round(model, data_path, device, noise_scheduler, epochs=8):

    dataset = MRIDataset(data_path)

    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    model.train()

    for _ in range(epochs):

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

    return model.state_dict()