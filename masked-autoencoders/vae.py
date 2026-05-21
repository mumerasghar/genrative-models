import torch

from torch import nn
from torch.nn import functional as F

from torchvision.datasets import MNIST

from matplotlib import pyplot as plt
import torchvision.transforms as transforms

from torch.utils.data import DataLoader
from torch.utils.data import random_split
from tqdm import tqdm
import torch.optim as optim


class Encoder(nn.Module):
    def __init__(self, latent_dim=128, input_channels=1, c_hid=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, c_hid,
                      kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(c_hid, 2*c_hid, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(2 * c_hid, 2 * c_hid, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(2 * c_hid, 2 * c_hid, kernel_size=3,
                      padding=1, stride=2),  # 8x8 => 4x4
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(294, latent_dim)
        )

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.linear = nn.Sequential(
            nn.Linear(128, 294),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels=6, out_channels=8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=8, out_channels=12,
                      kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=12, out_channels=16,
                      kernel_size=3, padding=1),
            nn.Tanh(),
            nn.PixelShuffle(4)
        )

    def forward(self, x):
        x = self.linear(x)
        x = x.reshape(x.shape[0], 6, 7, 7)
        return self.decoder(x)


class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            Encoder(),
            Decoder()
        )

    def forward(self, input):
        return self.network(input)


dataset = MNIST(root="./data/", download=True, transform=transforms.ToTensor())
train_data, val_data = random_split(dataset, [50_000, 10_000])

batch_size = 128
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)


def train(model, loss_fn, optimizer, train_data, val_data, epochs):
    model.train()
    losses = []
    for epoch in range(epochs):
        pbar = tqdm(train_loader, desc="Training", unit="batch")
        for _iteration, (x, y) in enumerate(pbar):
            y_pred = model(x)

            loss = loss_fn(y_pred, x)

            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())
            optimizer.zero_grad()

            if _iteration % 20 == 0:
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})


def run_training():
    print("starting training")
    model = AutoEncoder()
    optimizer = optim.AdamW(model.parameters(), lr=0.0001)
    train(model, F.mse_loss, optimizer, train_data, val_data, 100)
    return model

