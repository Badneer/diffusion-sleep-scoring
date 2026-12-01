import pyedflib
import numpy as np
import matplotlib.pyplot as plt
import csv

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

COHORTS = ("A", "B", "D")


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

def inspect_edf(edf_file):
    with pyedflib.EdfReader(str(edf_file)) as reader:
        print(f"\nRecording: {edf_file.stem}")
        print(f"Duration: {reader.getFileDuration()} seconds")

        for channel_index in range(reader.signals_in_file):
            label = reader.getLabel(channel_index)
            sampling_rate = reader.getSampleFrequency(channel_index)
            unit = reader.getPhysicalDimension(channel_index)

            print(
                f"Channel {channel_index}: {label} | "
                f"{sampling_rate} Hz | {unit}"
            )

def read_first_epoch(edf_file):
    epoch_seconds = 4
    expected_channels = ["EEG1", "EEG2", "EMG"]

    with pyedflib.EdfReader(str(edf_file)) as reader:
        channel_labels = [
            label.strip()
            for label in reader.getSignalLabels()
        ]

        if channel_labels != expected_channels:
            raise ValueError(
                f"Unexpected channels: {channel_labels}"
            )

        channels = []

        for channel_index in range(3):
            sampling_rate = reader.getSampleFrequency(channel_index)

            if sampling_rate != 128:
                raise ValueError(
                    f"Expected 128 Hz, found {sampling_rate} Hz"
                )

            samples_per_epoch = int(epoch_seconds * sampling_rate)

            signal = reader.readSignal(
                channel_index,
                start=0,
                n=samples_per_epoch,
                digital=False,
            )

            if len(signal) != samples_per_epoch:
                raise ValueError(
                    f"Channel {channel_index}: incomplete epoch"
                )

            channels.append(signal)

    epoch = np.stack(channels, axis=0)

    return epoch

def plot_epoch(epoch, sampling_rate, recording_name):
    channel_names = ("EEG1", "EEG2", "EMG")

    time = np.arange(epoch.shape[1]) / sampling_rate

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 7),
        sharex=True,
    )

    for channel_index, ax in enumerate(axes):
        ax.plot(
            time,
            epoch[channel_index],
            linewidth=0.8,
        )

        ax.set_ylabel(f"{channel_names[channel_index]}\n(µV)")
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Time (seconds)")
    axes[-1].set_xlim(0, epoch.shape[1] / sampling_rate)

    fig.suptitle(
        f"{recording_name}: first four-second epoch — before normalization"
    )
    fig.tight_layout()

    output_dir = PROJECT_ROOT / "results" / "preprocessing"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{recording_name}_first_epoch.png"

    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Epoch plot saved to: {output_file}")

def check_epoch_count(pair):
    epoch_seconds = 4

    with pyedflib.EdfReader(str(pair["edf_file"])) as reader:
        duration = reader.getFileDuration()

    expected_epochs, remainder = divmod(duration, epoch_seconds)

    if remainder != 0:
        raise ValueError(
            f"{pair['recording']}: duration is not a multiple "
            f"of {epoch_seconds} seconds"
        )

    expected_epochs = int(expected_epochs)

    with pair["scoring_file"].open(
        newline="",
        encoding="utf-8",
    ) as file:
        reader = csv.reader(file)
        scoring_rows = sum(1 for row in reader)

    if scoring_rows != expected_epochs:
        raise ValueError(
            f"{pair['recording']}: "
            f"{expected_epochs} EDF epochs but "
            f"{scoring_rows} scoring rows"
        )

    print(
        f"{pair['recording']}: "
        f"{scoring_rows} scoring rows match "
        f"{expected_epochs} EDF epochs"
    )

if __name__ == "__main__":
    pairs = find_recording_pairs()

    for pair in pairs:
        print(f"{pair['recording']}: CSV -> EDF found")

    print(f"Total recording pairs: {len(pairs)}")

    print("\nInspecting the first recording...")
    first_pair = pairs[0]
    inspect_edf(first_pair["edf_file"])

    print("\nReading the first epoch...")
    epoch = read_first_epoch(first_pair["edf_file"])

    print(f"\nEpoch shape: {epoch.shape}")
    print(f"Data type: {epoch.dtype}")
    print("First five EEG1 values:", epoch[0, :5])

    plot_epoch(
        epoch,
        sampling_rate=128,
        recording_name=first_pair["recording"],
    )
    
    print("\nChecking epoch counts:")

    for pair in pairs:
        check_epoch_count(pair)