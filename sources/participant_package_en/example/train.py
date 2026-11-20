"""Train the conditional DDPM on public spike trials and save its final EMA weights."""

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from example import checkpoint_path, select_device
from example.model import build_model, diffusion_scheduler, training_loss
from src.dataloader import load_blocks, load_images
from src.spike_counts import SpikeCountDataset, count_spikes

EMA_DECAY = 0.999


def load_training_images(root):
    """Load native 64 by 64 grayscale training targets with one channel."""
    return torch.from_numpy(load_images(root))[:, None]


def make_loaders(dataset, batch_size):
    """Split by picture and build the training and validation loaders."""
    target_indices = dataset.targets.numpy()
    pictures = np.unique(target_indices)
    if len(pictures) < 2:
        raise ValueError("Training and validation require at least two distinct pictures.")
    shuffled_pictures = np.random.default_rng(42).permutation(pictures)
    n_validation = max(1, round(0.1 * len(pictures)))
    validation_pictures = set(shuffled_pictures[:n_validation])

    # All trials of a validation picture go into the validation set.
    train_indices = []
    validation_indices = []
    for sample_index, picture_index in enumerate(target_indices):
        if picture_index in validation_pictures:
            validation_indices.append(sample_index)
        else:
            train_indices.append(sample_index)

    # Batch the small count vectors and picture indices, then look up the images.
    examples = TensorDataset(dataset.counts, dataset.targets)
    train = Subset(examples, train_indices)
    validation = Subset(examples, validation_indices)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation, batch_size=batch_size, shuffle=False)
    return train_loader, validation_loader


def batch_images(image_bank, picture_indices):
    """Fetch a batch of original targets and scale its pixels to [-1, 1]."""
    images = image_bank[picture_indices.to(image_bank.device)].float()
    return images.div_(127.5).sub_(1)


def train_epoch(model, ema, scheduler, loader, optimizer, device, image_bank):
    """Fit the DDPM for one epoch and track its exponential moving average."""
    model.train()
    total_loss = torch.zeros((), device=device)
    for spikes, picture_indices in loader:
        spikes = spikes.to(device)
        images = batch_images(image_bank, picture_indices)

        optimizer.zero_grad(set_to_none=True)
        loss = training_loss(model, scheduler, images, spikes)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for average, parameter in zip(ema.parameters(), model.parameters()):
                average.lerp_(parameter, 1 - EMA_DECAY)
            total_loss += loss.detach() * len(spikes)
    return total_loss.item() / len(loader.dataset)


@torch.no_grad()
def validate(model, scheduler, loader, device, image_bank):
    """Measure the denoising loss on held-out pictures with the same noise each epoch."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(742)
    total_loss = torch.zeros((), device=device)
    for spikes, picture_indices in loader:
        spikes = spikes.to(device)
        images = batch_images(image_bank, picture_indices)
        loss = training_loss(model, scheduler, images, spikes, generator=generator)
        total_loss += loss * len(spikes)
    return total_loss.item() / len(loader.dataset)


def fit(dataset, path, args, device):
    """Train one model and save the EMA weights at the requested final epoch."""
    train_loader, validation_loader = make_loaders(dataset, args.batch_size)
    model = build_model(dataset.n_features).to(device, memory_format=torch.channels_last)
    ema = deepcopy(model).eval().requires_grad_(False)
    scheduler = diffusion_scheduler()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4,
                                  weight_decay=0.01, fused=device.type == "cuda")

    n_train = len(train_loader.dataset)
    n_validation = len(validation_loader.dataset)
    print(f"Training {path.parent.name}/{path.stem}: {n_train} train, {n_validation} validation", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, ema, scheduler, train_loader, optimizer, device, dataset.images)
        validation_loss = validate(ema, scheduler, validation_loader, device, dataset.images)
        if not np.isfinite((train_loss, validation_loss)).all():
            raise ValueError(f"Non-finite DDPM loss in epoch {epoch}.")
        print(
            f"  Epoch {epoch:02d}: train loss={train_loss:.6f}, validation loss={validation_loss:.6f}",
            flush=True,
        )
    temporary = path.with_suffix(".tmp")
    torch.save({"inputs": dataset.n_features, "state_dict": ema.state_dict(), "epoch": args.epochs}, temporary)
    temporary.replace(path)
    print(f"Finished {path.parent.name}/{path.stem} after {args.epochs} epochs.", flush=True)


def train_models(args, selected_groups=None):
    """Train each requested mouse/session group using its public training trials."""
    device = select_device(args.device)
    print(f"Device: {device}", flush=True)
    torch.set_num_threads(4)
    # Store one copy of the picture bank on the training device.
    images = load_training_images(args.data).to(device)
    groups = defaultdict(list)
    for block in load_blocks(args.data, split="train"):
        # This example converts raw spike events into 50 ms count vectors.
        counts = count_spikes(block, bin_ms=50)
        labels = block.targets
        if len(counts) == 0:
            raise ValueError(f"No training samples for {block.mouse}/{block.session}.")
        # Tasks 1 and 3 use the same session. Task 2 pools training sessions per mouse.
        if args.task != "task2":
            groups[block.mouse, block.session].append((counts, labels))
        if args.task in (None, "task2"):
            groups[block.mouse, None].append((counts, labels))

    if not groups:
        raise ValueError("No training data found.")
    if selected_groups is not None:
        selected_groups = set(selected_groups)
        missing_groups = selected_groups - groups.keys()
        if missing_groups:
            raise ValueError(f"Unknown model groups: {missing_groups}")
    for (mouse, session), rows in groups.items():
        if selected_groups is not None and (mouse, session) not in selected_groups:
            continue
        torch.manual_seed(42)
        path = checkpoint_path(args.output, mouse, session)
        counts, labels = zip(*rows)
        dataset = SpikeCountDataset(np.concatenate(counts), np.concatenate(labels), images)
        fit(dataset, path, args, device)


def main():
    """Read the training arguments and start the example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--task", choices=("task1", "task2", "task3"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", help="Override automatic device selection, for example cpu")
    parser.add_argument("--groups", nargs="+", metavar="MOUSE/SESSION",
                        help="Train selected mouse/session groups only. Use across_sessions for task2.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("--epochs and --batch-size must be positive")
    groups = None
    if args.groups:
        groups = set()
        for group in args.groups:
            mouse, _, session = group.partition("/")
            if not mouse or not session:
                parser.error("Each group must be MOUSE/SESSION.")
            groups.add((mouse, None if session == "across_sessions" else session))
    train_models(args, selected_groups=groups)


if __name__ == "__main__":
    main()
