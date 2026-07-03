import torch

class Diffusion:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        self.timesteps = timesteps

        self.beta = torch.linspace(beta_start, beta_end, timesteps)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def add_noise(self, x, t):
        noise = torch.randn_like(x)
        alpha_hat_t = self.alpha_hat[t].view(-1, 1, 1, 1).to(x.device)
        return torch.sqrt(alpha_hat_t) * x + torch.sqrt(1 - alpha_hat_t) * noise, noise
