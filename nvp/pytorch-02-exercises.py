from __future__ import annotations
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.utils import make_grid
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, TensorDataset
from huggingface_hub.utils import enable_progress_bars, logging as hub_logging
from datasets import load_dataset
import torch.nn.functional as F
import torch.nn as nn
import torch
import matplotlib.pyplot as plt

import copy
import importlib.util
import math
import os
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="IProgress not found.*")
warnings.filterwarnings(
    "ignore", message="You are sending unauthenticated requests.*")

required_packages = {
    "datasets": "datasets",
}
missing_packages = [
    pip_name
    for import_name, pip_name in required_packages.items()
    if importlib.util.find_spec(import_name) is None
]
if missing_packages:
    print(f"Installing missing packages: {missing_packages}")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *missing_packages]
    )


enable_progress_bars()
hub_logging.set_verbosity_warning()

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_printoptions(precision=3, sci_mode=False)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif (
    getattr(torch.backends, "mps", None) is not None
    and torch.backends.mps.is_available()
):
    device = torch.device("mps")
else:
    device = torch.device("cpu")
RUN_CHECKS = False


def checks_are_off(exercise_name: str) -> None:
    print(
        f"{exercise_name}: checks skipped. Set RUN_CHECKS = True after solving this exercise."
    )


print("PyTorch:", torch.__version__)
print("device:", device)
if device.type == "cuda":
    print("CUDA device:", torch.cuda.get_device_name(0))
print("RUN_CHECKS:", RUN_CHECKS)


SMOKE_TEST = os.getenv("NOTEBOOK_SMOKE_TEST", "0") == "1"
IN_COLAB = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ

DATASET_ID = "fashion_mnist"
IMAGE_SIZE = 32

if SMOKE_TEST:
    TRAIN_EXAMPLES = 512
    VALID_EXAMPLES = 128
    TEST_EXAMPLES = 128
    BATCH_SIZE = 64
    AE_EPOCHS = 1
    FLOW_EPOCHS = 1
    AE_LATENT_DIM = 16
    FLOW_LAYERS = 2
    FLOW_HIDDEN = 64
    MAX_TRAIN_BATCHES = 2
    MAX_VALID_BATCHES = 2
elif device.type in {"cuda", "mps"}:
    TRAIN_EXAMPLES = 20_000
    VALID_EXAMPLES = 5_000
    TEST_EXAMPLES = 5_000
    BATCH_SIZE = 128
    AE_EPOCHS = 10
    FLOW_EPOCHS = 20
    AE_LATENT_DIM = 32
    FLOW_LAYERS = 8
    FLOW_HIDDEN = 128
    MAX_TRAIN_BATCHES = None
    MAX_VALID_BATCHES = None
else:
    TRAIN_EXAMPLES = 10_000
    VALID_EXAMPLES = 2_000
    TEST_EXAMPLES = 2_000
    BATCH_SIZE = 64
    AE_EPOCHS = 5
    FLOW_EPOCHS = 10
    AE_LATENT_DIM = 32
    FLOW_LAYERS = 6
    FLOW_HIDDEN = 96
    MAX_TRAIN_BATCHES = None
    MAX_VALID_BATCHES = None

CHANNELS = 1
IMAGE_SHAPE = (CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
LEARNING_RATE_AE = 1e-3
LEARNING_RATE_FLOW = 5e-4
WEIGHT_DECAY = 1e-5
AE_L1_WEIGHT = 0.25
FLOW_TOPOLOGY = [FLOW_HIDDEN]
FLOW_USE_PERMUTATION = True
FLOW_BATCH_NORM = True
NUM_CLASSES = 10
NUM_WORKERS = 2
DATALOADER_WORKER_KWARGS = {"num_workers": NUM_WORKERS}
if NUM_WORKERS > 0 and sys.platform != "win32":
    DATALOADER_WORKER_KWARGS["multiprocessing_context"] = "fork"

config = {
    "dataset": DATASET_ID,
    "image_size": IMAGE_SIZE,
    "train_examples": TRAIN_EXAMPLES,
    "valid_examples": VALID_EXAMPLES,
    "test_examples": TEST_EXAMPLES,
    "batch_size": BATCH_SIZE,
    "ae_epochs": AE_EPOCHS,
    "flow_epochs": FLOW_EPOCHS,
    "ae_latent_dim": AE_LATENT_DIM,
    "flow_layers": FLOW_LAYERS,
    "flow_hidden": FLOW_HIDDEN,
    "num_workers": NUM_WORKERS,
    "smoke_test": SMOKE_TEST,
    "colab_detected": IN_COLAB,
}


def select_first(split, n_examples: int):
    if n_examples > len(split):
        raise ValueError(
            f"Requested {n_examples} examples, but split has only {len(split)} rows."
        )
    return split.select(range(n_examples))


print(f"Loading {DATASET_ID} from Hugging Face...")
dataset_dict = load_dataset(DATASET_ID)
shuffled_train = dataset_dict["train"].shuffle(seed=SEED)
valid_pool = shuffled_train.select(range(10_000))
train_pool = shuffled_train.select(range(10_000, len(shuffled_train)))
test_pool = dataset_dict["test"].shuffle(seed=SEED + 1)

train_rows = select_first(train_pool, TRAIN_EXAMPLES)
valid_rows = select_first(valid_pool, VALID_EXAMPLES)
test_rows = select_first(test_pool, TEST_EXAMPLES)

image_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ]
)


class ImageTensorDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        # TODO: return (image_tensor, label) for one row.
        # Convert the PIL image to grayscale with .convert("L") before applying the transform.
        row = self.rows[index]
        image = row["image"].convert("L")
        label = int(row["label"])
        return (self.transform(image), label)


train_dataset = ImageTensorDataset(train_rows, image_transform)
valid_dataset = ImageTensorDataset(valid_rows, image_transform)
test_dataset = ImageTensorDataset(test_rows, image_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=(device.type == "cuda"),
    **DATALOADER_WORKER_KWARGS,
)
valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=(device.type == "cuda"),
    **DATALOADER_WORKER_KWARGS,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=(device.type == "cuda"),
    **DATALOADER_WORKER_KWARGS,
)

batch, label_batch = next(iter(train_loader))
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


class ConvAutoencoder(nn.Module):
    def __init__(self, image_shape, latent_dim: int):
        super().__init__()
        self.encoder_channels = (32, 64, 128)
        self.mlp_hidden_dim = 512
        c1, c2, c3 = self.encoder_channels

        self.encoder = nn.Sequential(
            nn.Conv2d(image_shape[0], c1, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(c1, affine=True),
            nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(c2, affine=True),
            nn.ReLU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(c3, affine=True),
            nn.ReLU(),
        )

        with torch.no_grad():
            encoded = self.encoder(torch.zeros(1, *image_shape))
        self.conv_shape = tuple(encoded.shape[1:])
        self.flat_dim = encoded.numel()

        self.bottleneck = nn.Sequential(
            nn.Linear(self.flat_dim, self.mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.mlp_hidden_dim, latent_dim),
        )

        self.decoder_input = nn.Sequential(
            nn.Linear(latent_dim, self.mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.mlp_hidden_dim, self.flat_dim),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c3, c2, kernel_size=3, padding=1, stride=1),
            nn.InstanceNorm2d(c2, affine=True),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c1, image_shape[0], kernel_size=3, padding=1, stride=1),
        )

    def encode(self, x):
        return self.bottleneck(self.encoder(x).flatten(1))

    def decode_logits(self, z):
        z = self.decoder_input(z).view(z.size(0), *self.conv_shape)
        return self.decoder(z)

    def decode(self, z):
        return F.sigmoid(self.decode_logits(z))

    def forward(self, x):
        return self.decode(self.encode(x))

    def loss_terms(self, x):
        reconstruction = self.forward(x)
        bce = F.binary_cross_entropy(reconstruction.clamp(
            1e-6, 1.0 - 1e-6), x, reduction="none").flatten(1).mean(dim=1)
        l1 = F.l1_loss(reconstruction, x,
                       reduction="none").flatten(1).mean(dim=1)
        reconstruction_loss = bce + AE_L1_WEIGHT * l1
        return {
            "loss": reconstruction_loss.mean(),
            "reconstruction_loss": reconstruction_loss.mean(),
            "reconstruction_bce": bce.mean(),
            "reconstruction_l1": l1.mean(),
        }

    def reconstruct(self, x):
        return self(x).clamp(0.0, 1.0)


def train_autoencoder_epoch(model, loader, optimizer, max_batches=None):
    model.train()
    totals = {"loss": 0.0, "bce": 0.0, "l1": 0.0, "batches": 0, "examples": 0}
    for image, _labels in loader:
        image = image.to(device)

        optimizer.zero_grad(set_to_none=True)
        terms = model.loss_terms(image)
        terms["reconstruction_loss"].backward()
        optimizer.step()

        batch_size = image.size(0)
        totals["loss"] += terms["reconstruction_loss"].detach().item() * \
            batch_size
        totals["bce"] += terms["reconstruction_bce"].detach().item() * \
            batch_size
        totals["l1"] += terms["reconstruction_l1"].detach().item() * batch_size

        totals["examples"] += batch_size
        totals["batches"] += 1

        if max_batches is not None and totals["batches"] >= max_batches:
            break
    return {
        "reconstruction_loss": totals["loss"] / totals["examples"],
        "reconstruction_bce": totals["bce"] / totals["examples"],
        "reconstruction_l1": totals["l1"] / totals["examples"],
        "examples": totals["examples"],
        "batches": totals["batches"],
    }


def evaluate_autoencoder(model, loader, max_batches=None):
    model.eval()
    totals = {"loss": 0.0, "bce": 0.0, "l1": 0.0, "batches": 0, "examples": 0}

    for images, _labels in loader:
        images = images.to(device)
        reconstruction = model(images)
        terms = model.loss_terms(reconstruction)

        batch_size = images.size(0)
        totals["loss"] += terms["reconstruction_loss"].detach().item() * \
            batch_size
        totals["bce"] += terms["reconstruction_bce"].detach().item() * \
            batch_size
        totals["l1"] += terms["reconstruction_l1"].detach().item() * batch_size

        totals["examples"] += batch_size
        totals["batches"] += 1

        if max_batches is not None and totals["batches"] >= max_batches:
            break
    return {
        "reconstruction_loss": totals["loss"] / totals["examples"],
        "reconstruction_bce": totals["bce"] / totals["examples"],
        "reconstruction_l1": totals["l1"] / totals["examples"],
        "examples": totals["examples"],
        "batches": totals["batches"],
    }


def train_ae():
    ae_model = ConvAutoencoder(IMAGE_SHAPE, AE_LATENT_DIM).to(device)
    ae_optimizer = torch.optim.AdamW(
        ae_model.parameters(), lr=LEARNING_RATE_AE, weight_decay=WEIGHT_DECAY
    )
    ae_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        ae_optimizer, T_max=AE_EPOCHS)
    ae_history = []
    if train_loader is None:
        print("TODO: finish Exercise 1 before training the autoencoder.")
    else:
        for epoch in range(AE_EPOCHS):
            lr = ae_optimizer.param_groups[0]["lr"]
            train_metrics = train_autoencoder_epoch(
                ae_model, train_loader, ae_optimizer, MAX_TRAIN_BATCHES
            )
            valid_metrics = evaluate_autoencoder(
                ae_model, valid_loader, MAX_VALID_BATCHES)

            row = {
                "epoch": epoch,
                "lr": lr,
                "train_reconstruction_loss": train_metrics["reconstruction_loss"],
                "valid_reconstruction_loss": valid_metrics["reconstruction_loss"],
                "valid_bce": valid_metrics["reconstruction_bce"],
                "valid_l1": valid_metrics["reconstruction_l1"],
            }

            ae_history.append(row)
            ae_scheduler.step()

            print(
                f"autoencoder epoch {epoch:02d} | lr {lr:.2e} | "
                f"train loss {row['train_reconstruction_loss']:.4f} | "
                f"valid loss {row['valid_reconstruction_loss']:.4f} | "
                f"valid L1 {row['valid_l1']:.4f}"
            )

    ae_valid_metrics = evaluate_autoencoder(
        ae_model, valid_loader, max_batches=MAX_VALID_BATCHES)
    ae_test_metrics = evaluate_autoencoder(
        ae_model, test_loader, max_batches=MAX_VALID_BATCHES)
    ae_originals = next(iter(test_loader))[0][:16].to(device)

    with torch.inference_mode():
        ae_reconstructions = ae_model.reconstruct(ae_originals).detach().cpu()

    ae_originals = ae_originals.detach().cpu()
    print("autoencoder validation:", ae_valid_metrics)
    print("autoencoder test:", ae_test_metrics)


if __name__ == "__main__":
    train_ae()
