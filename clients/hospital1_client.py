import sys
import os

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)
import flwr as fl
import torch
from diffusion.unet import UNet
from diffusion.train_federated import train_one_round


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_PATH = "data/raw/hospital1"


class HospitalClient(fl.client.NumPyClient):
    def __init__(self):
        self.model = UNet().to(DEVICE)

    def get_parameters(self, config):
        return [v.cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = dict(
            zip(self.model.state_dict().keys(),
                [torch.tensor(p) for p in parameters])
        )
        self.model.load_state_dict(state_dict)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        new_state = train_one_round(
            self.model, DATA_PATH, DEVICE, epochs=1
        )
        return (
            [v.cpu().numpy() for v in new_state.values()],
            len(new_state),
            {}
        )

    def evaluate(self, parameters, config):
        return 0.0, len(self.model.state_dict()), {}


fl.client.start_numpy_client(
    server_address="127.0.0.1:8080",
    client=HospitalClient()
)
