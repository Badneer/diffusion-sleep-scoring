"""Replot saved training and validation losses without retraining."""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import numpy as np

from src.visualize import plot_losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Existing experiment result folder")
    parser.add_argument("--window", type=int,
                        help="Override curve smoothing without changing checkpoint selection")
    args = parser.parse_args()
    if args.window is not None and args.window < 1:
        parser.error("--window must be positive")
    folder = args.folder.resolve()
    train_losses = np.load(folder / f"losses_{folder.name}.npy")
    val_losses = np.load(folder / f"validation_losses_{folder.name}.npy")
    output_path = folder / "training_loss.png"
    config_path = folder / f"config_{folder.name}.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    selection_window = config.get("training", {}).get("selection_window", 1)
    plot_losses(train_losses, val_losses, output_path, window=args.window,
                selection_window=selection_window,
                selection_start_epoch=config.get("training", {}).get("selection_start_epoch", 1))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
