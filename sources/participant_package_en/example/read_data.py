"""Show how to read per-trial spike matrices."""

import argparse

from src.dataloader import load_dataset


def show_dataset(name, dataset):
    """Show the spike matrix dimensions and sample metadata."""
    total_trials = sum(len(sample['trials']) for sample in dataset)
    sample = dataset[0]
    trials = sample['trials']
    print(f"{name}: {len(dataset)} samples, {total_trials} trials")
    print(f"  First sample: {sample['mouse']}/{sample['session']}, ID {sample['sample_id']}")
    print("  Spike matrix shape (trials, units, time bins):", trials.shape)
    print("  Active cells in trial 1:", int(trials[0].sum()))
    if 'image' in sample:
        print("  Training image shape:", sample['image'].shape)


def main():
    """Read the shared training set and the three task test sets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data', help='Data directory containing catalog.json')
    args = parser.parse_args()

    show_dataset('Training set', load_dataset(args.data))
    for task in ('task1', 'task2', 'task3'):
        show_dataset(task, load_dataset(args.data, split='test', task=task))


if __name__ == '__main__':
    main()
