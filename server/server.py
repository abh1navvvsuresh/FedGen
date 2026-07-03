import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import flwr as fl
import torch
from diffusion.unet import UNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_initial_parameters():
    model = UNet().to(DEVICE)
    return [val.cpu().numpy() for val in model.state_dict().values()]


class SaveModelStrategy(fl.server.strategy.FedAvg):

    def aggregate_fit(self, server_round, results, failures):

        aggregated = super().aggregate_fit(server_round, results, failures)

        if aggregated is not None:

            parameters, _ = aggregated

            model = UNet().to(DEVICE)

            state_dict = dict(
                zip(
                    model.state_dict().keys(),
                    fl.common.parameters_to_ndarrays(parameters),
                )
            )

            model.load_state_dict(
                {k: torch.tensor(v).to(DEVICE) for k, v in state_dict.items()}
            )

            torch.save(model.state_dict(), "global_model.pth")

            print(f"[INFO] Global model saved after round {server_round}")

        return aggregated


strategy = SaveModelStrategy(
    initial_parameters=fl.common.ndarrays_to_parameters(
        get_initial_parameters()
    ),
    fraction_fit=1.0,
    min_fit_clients=3,
    min_available_clients=3,
)

print("Federated Diffusion Server Started")

fl.server.start_server(
    server_address="127.0.0.1:8080",
    config=fl.server.ServerConfig(num_rounds=50),
    strategy=strategy,
)