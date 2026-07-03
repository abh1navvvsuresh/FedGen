import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import flwr as fl
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from diffusion.unet import UNet
from diffusion.train_local import MRIDataset
import torch.nn as nn
import torch.optim as optim

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_PATH = os.path.join("data", "hospital3")

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

dataset = MRIDataset(DATA_PATH, transform)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

model = UNet().to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()


class HospitalClient(fl.client.NumPyClient):

    def get_parameters(self, config):
        return [val.cpu().numpy() for val in model.state_dict().values()]

    def set_parameters(self, parameters):
        params_dict = zip(model.state_dict().keys(), parameters)

        state_dict = {k: torch.tensor(v).to(DEVICE) for k, v in params_dict}

        model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):

        self.set_parameters(parameters)

        model.train()

        LOCAL_EPOCHS = 8  # increased epochs

        for epoch in range(LOCAL_EPOCHS):

            for x in loader:

                x = x.to(DEVICE)

                noise = torch.randn_like(x)

                noisy_x = x + noise

                pred = model(noisy_x)

                loss = criterion(pred, noise)

                optimizer.zero_grad()

                loss.backward()

                optimizer.step()

        print("Hospital1 local training finished")

        return self.get_parameters(config), len(dataset), {}

    def evaluate(self, parameters, config):

        return 0.0, len(dataset), {}


fl.client.start_numpy_client(
    server_address="127.0.0.1:8080",
    client=HospitalClient(),
)