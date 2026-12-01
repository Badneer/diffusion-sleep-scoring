import pyedflib
import numpy as np
import matplotlib.pyplot as plt
import csv
import json

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

COHORTS = ("A", "B", "D")
CHANNEL_NAMES = ["EEG1", "EEG2", "EMG"]
SAMPLING_RATE = 128  # Hz
EPOCH_SECONDS = 4 # seconds
SAMPLES_PER_EPOCH = EPOCH_SECONDS * SAMPLING_RATE

SPLIT_SEED = 42
SPLIT_COUNTS = {
    "A": {"train": 2, "validation": 1, "test": 1},
    "B": {"train": 2, "validation": 1, "test": 1},
    "D": {"train": 4, "validation": 1, "test": 1},
}

LABEL_TO_ID = {
    "w": 0,
    "n": 1,
    "r": 2,
}

def find_recording_pairs():
    pairs = []

    for cohort in COHORTS:
        cohort_dir = DATA_DIR / f"Cohort{cohort}"
        scoring_dir = cohort_dir / "scorings"
        recording_dir = cohort_dir / "recordings"

        scoring_files = sorted(scoring_dir.glob("*.csv"))
        recording_files = sorted(recording_dir.glob("*.edf"))

        if not scoring_files:
            raise FileNotFoundError(
                f"No scoring CSV files found in: {scoring_dir}"
            )

        scoring_names = {file.stem for file in scoring_files}
        recording_names = {file.stem for file in recording_files}

        if scoring_names != recording_names:
            missing_edf = scoring_names - recording_names
            missing_csv = recording_names - scoring_names

            raise ValueError(
                f"Cohort {cohort}: unmatched files. "
                f"Missing EDF: {sorted(missing_edf)}. "
                f"Missing CSV: {sorted(missing_csv)}."
            )

        for scoring_file in scoring_files:
            recording_file = recording_dir / f"{scoring_file.stem}.edf"

            pairs.append({
                "cohort": cohort,
                "recording": scoring_file.stem,
                "edf_file": recording_file,
                "scoring_file": scoring_file,
            })

    return pairs

def split_recordings(pairs):
    rng = np.random.default_rng(SPLIT_SEED)

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for cohort in COHORTS:
        cohort_pairs = []

        for pair in pairs:
            if pair["cohort"] == cohort:
                cohort_pairs.append(pair)

        expected_count = sum(SPLIT_COUNTS[cohort].values())

        if len(cohort_pairs) != expected_count:
            raise ValueError(
                f"Cohort {cohort}: expected {expected_count} recordings, "
                f"found {len(cohort_pairs)}"
            )

        rng.shuffle(cohort_pairs)

        train_end = SPLIT_COUNTS[cohort]["train"]
        validation_end = train_end + SPLIT_COUNTS[cohort]["validation"]
        test_end = validation_end + SPLIT_COUNTS[cohort]["test"]

        splits["train"].extend(cohort_pairs[:train_end])
        splits["validation"].extend(
            cohort_pairs[train_end:validation_end]
        )
        splits["test"].extend(cohort_pairs[validation_end:test_end])

    return splits

def select_epochs(scoring_file):
    epoch_indices = []
    labels = []

    with scoring_file.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)

        for epoch_index, row in enumerate(reader):
            expert_1 = row[1].strip()
            expert_2 = row[2].strip()

            # Selection filter
            if expert_1 == expert_2 and expert_1 in LABEL_TO_ID:
                epoch_indices.append(epoch_index)
                labels.append(LABEL_TO_ID[expert_1])
    
    return epoch_indices, labels

def load_recording(pair):
    epoch_indices, labels = select_epochs(pair["scoring_file"])

    epochs = []

    with pyedflib.EdfReader(str(pair["edf_file"])) as reader:
        for epoch_index in epoch_indices:
            start_sample = epoch_index * SAMPLES_PER_EPOCH

            channels = []

            for channel_index in range(len(CHANNEL_NAMES)):
                signal = reader.readSignal(
                    channel_index,
                    start=start_sample,
                    n=SAMPLES_PER_EPOCH,
                    digital=False,
                )
                channels.append(signal)

            epoch = np.stack(channels, axis=0)
            epochs.append(epoch)
        
    epochs = np.stack(epochs, axis=0)
    labels = np.asarray(labels, dtype=np.int64)
    epoch_indices = np.asarray(epoch_indices, dtype=np.int64)

    return epochs, labels, epoch_indices

def load_split(pairs):
    epoch_batches = []
    label_batches = []
    recording_id_batches = []
    epoch_index_batches = []

    for pair in pairs:
        print(f"Loading {pair['recording']}...", flush=True)
        epochs, labels, epoch_indices = load_recording(pair)
        print(
            f"  Retained epochs: {len(labels)} | Shape: {epochs.shape}",
            flush=True,
        )

        epoch_batches.append(epochs)
        label_batches.append(labels)
        recording_ids = np.full(
            len(labels),
            pair["recording"],
        )

        recording_id_batches.append(recording_ids)
        epoch_index_batches.append(epoch_indices)

    all_epochs = np.concatenate(epoch_batches, axis=0)
    all_labels = np.concatenate(label_batches, axis=0)
    all_recording_ids = np.concatenate(recording_id_batches, axis=0)
    all_epoch_indices = np.concatenate(epoch_index_batches, axis=0)

    return all_epochs, all_labels, all_recording_ids, all_epoch_indices

def fit_normalization(training_epochs):
    mean = training_epochs.mean(axis=(0, 2), keepdims=True)
    std = training_epochs.std(axis=(0, 2), keepdims=True)

    return mean, std

def apply_normalization(epochs, mean, std):
    normalized_epochs = (epochs - mean) / std

    if not np.all(np.isfinite(mean)):
        raise ValueError("Normalization means must be finite")

    if not np.all(np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Normalization standard deviations must be finite and positive")

    return normalized_epochs

def save_split(output_dir, split_name, epochs, labels, recording_ids, epoch_indices):
    output_file = output_dir / f"{split_name}.npz"
    np.savez(
        output_file,
        epochs=epochs,
        labels=labels,
        recording_ids=recording_ids,
        epoch_indices=epoch_indices,
    )
    print(f"Saved: {output_file}", flush=True)

def save_manifest(output_dir, splits):
    recording_splits = {}

    for split_name, split_pairs in splits.items():
        recording_splits[split_name] = []

        for pair in split_pairs:
            recording_splits[split_name].append({
                "cohort": pair["cohort"],
                "recording": pair["recording"],
            })

    manifest = {
        "cohorts": list(COHORTS),
        "channel_names": list(CHANNEL_NAMES),
        "sampling_rate_hz": SAMPLING_RATE,
        "epoch_seconds": EPOCH_SECONDS,
        "samples_per_epoch": SAMPLES_PER_EPOCH,
        "label_to_id": LABEL_TO_ID,
        "split_seed": SPLIT_SEED,
        "recording_splits": recording_splits,
        "selection_rule": "Both experts agree on w, n or r",
        "normalization": {
            "method": "per-channel standardization",
            "fit_data": "retained training epochs from A+B+D",
            "reduction_axes": [0, 2],
            "std_ddof": 0,
            "statistics_file": "normalization_stats.npz",
        },
    }

    output_file = output_dir / "preprocessing_manifest.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

def main():
    pairs = find_recording_pairs()
    splits = split_recordings(pairs)

    output_dir = DATA_DIR / "normalized"
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        training_epochs,
        training_labels,
        training_recording_ids,
        training_epoch_indices,
    ) = load_split(splits["train"])

    # 1. calculate mean and std from training_epochs.
    mean, std = fit_normalization(training_epochs)

    np.savez(
        output_dir / "normalization_stats.npz",
        mean=mean,
        std=std,
        channel_names=np.asarray(CHANNEL_NAMES),
    )

    # 2. Implement normalization of training_epochs
    normalized_training_epochs = apply_normalization(training_epochs, mean, std)

    save_split(output_dir, "train", normalized_training_epochs, training_labels, training_recording_ids, training_epoch_indices)
    del training_epochs, normalized_training_epochs
    del training_labels, training_recording_ids, training_epoch_indices

    (
        validation_epochs,
        validation_labels,
        validation_recording_ids,
        validation_epoch_indices,
    ) = load_split(splits["validation"])

    normalized_validation_epochs = apply_normalization(validation_epochs, mean, std)

    save_split(output_dir, "validation", normalized_validation_epochs, validation_labels, validation_recording_ids, validation_epoch_indices)
    del validation_epochs, normalized_validation_epochs
    del validation_labels, validation_recording_ids, validation_epoch_indices

    (
        test_epochs,
        test_labels,
        test_recording_ids,
        test_epoch_indices,
    ) = load_split(splits["test"])

    normalized_test_epochs = apply_normalization(test_epochs, mean, std)

    # Save the normalized data

    save_split(output_dir, "test", normalized_test_epochs, test_labels, test_recording_ids, test_epoch_indices)
    del test_epochs, normalized_test_epochs
    del test_labels, test_recording_ids, test_epoch_indices

    save_manifest(output_dir, splits)

if __name__ == "__main__" :
    main()
