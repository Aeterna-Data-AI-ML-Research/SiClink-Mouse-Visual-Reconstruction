"""Sample the conditional DDPM and export 64 by 64 PNGs and a submission ZIP."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from example import checkpoint_path, select_device
from example.model import MODEL_IMAGE_SIZE, build_model, diffusion_scheduler, sample_images
from src.dataloader import load_blocks, load_image_size
from src.spike_counts import count_spikes
from src.submission import pack_submission, save_images

TASKS = ("task1", "task2", "task3")


def load_model(path, device):
    """Load the final EMA checkpoint for a mouse and session."""
    weights = torch.load(path, map_location=device, weights_only=True)
    model = build_model(weights["inputs"]).to(device, memory_format=torch.channels_last)
    model.load_state_dict(weights["state_dict"])
    return model.eval(), weights["inputs"]


@torch.inference_mode()
def predict_task(task, folder, image_size, args, device):
    """Generate one image for each test sample in the requested blocks."""
    if image_size != MODEL_IMAGE_SIZE:
        raise ValueError(f"Expected test image size {MODEL_IMAGE_SIZE}.")
    blocks = load_blocks(args.data, split="test", task=task)
    scheduler = diffusion_scheduler()
    mouse = getattr(args, "mouse", None)
    sample_ids = []
    for block_index, block in enumerate(blocks):
        if mouse is not None and block.mouse != mouse:
            continue
        session = None if task == "task2" else block.session
        path = checkpoint_path(args.checkpoints, block.mouse, session)
        model, inputs = load_model(path, device)
        # Average binned spike counts across repeats of the same stimulus.
        ids = block.sample_ids
        counts = count_spikes(block, bin_ms=50)
        if counts.shape[1] != inputs:
            raise ValueError(f"Input size does not match the checkpoint for {block.mouse}/{block.session}.")
        seed = 5000 + 1000 * TASKS.index(task) + block_index
        generator = torch.Generator(device=device).manual_seed(seed)
        for start in range(0, len(ids), args.batch_size):
            stop = start + args.batch_size
            spikes = torch.from_numpy(counts[start:stop]).to(device)
            predictions = sample_images(model, scheduler, spikes, generator)
            if predictions.shape != (len(spikes), 1, *image_size):
                raise ValueError(f"Expected one native {image_size} grayscale image per sample.")
            save_images(predictions, ids[start:stop], folder, image_size)
        sample_ids.extend(ids.tolist())
        print(f"{task} {block.mouse}/{block.session}: generated {len(ids)} PNG files", flush=True)
    if not sample_ids:
        raise ValueError(f"No test data found for {task}.")
    return sample_ids


def main():
    """Read prediction arguments and publish the generated submission."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("submission"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--mouse", help="Generate files for the specified mouse only.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", help="Override automatic device selection, for example cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    device = select_device(args.device)
    print(f"Device: {device}", flush=True)
    torch.set_num_threads(4)
    image_size = load_image_size(args.data)
    tasks = (args.task,) if args.task else TASKS
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=True)
    archive = output.with_name(f"{output.name}.zip") if args.task is None and args.mouse is None else None
    destinations = [output / task for task in tasks]
    if archive is not None:
        destinations.append(archive)
    for path in destinations:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} already exists. Choose a new output directory.")

    # Publish the output only after all requested images and the ZIP are ready.
    with TemporaryDirectory(prefix=".predict-", dir=output.parent) as temp:
        staging = Path(temp)
        sample_ids_by_task = {}
        for task in tasks:
            folder = staging / task
            folder.mkdir()
            sample_ids_by_task[task] = predict_task(task, folder, image_size, args, device)
            print(f"{task}: generated {len(sample_ids_by_task[task])} PNG files", flush=True)
        if archive is not None:
            pack_submission(staging, staging / archive.name, sample_ids_by_task)

        published = []
        try:
            for destination in destinations:
                if destination.exists() or destination.is_symlink():
                    raise FileExistsError(f"{destination} already exists. Choose a new output directory.")
                (staging / destination.name).rename(destination)
                published.append(destination)
        except OSError:
            for path in reversed(published):
                path.rename(staging / path.name)
            raise

    print(f"Images saved to {output}", flush=True)
    if archive is not None:
        print(f"Submission archive saved to {archive}", flush=True)


if __name__ == "__main__":
    main()
