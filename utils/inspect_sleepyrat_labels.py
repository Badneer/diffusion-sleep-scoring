import csv
import matplotlib.pyplot as plt
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

CLEAN_LABELS = {"w", "n", "r"}
ARTIFACT_LABELS = {"1", "2", "3"}
KNOWN_LABELS = CLEAN_LABELS | ARTIFACT_LABELS


def count_labels(scoring_file):
    counts = {
        "keep": 0,
        "artifact": 0,
        "disagreement": 0,
        "unknown": 0,
    }

    kept_stages = {"w": 0, "n": 0, "r": 0}
    expert_1_clean = {"w": 0, "n": 0, "r": 0}
    expert_2_clean = {"w": 0, "n": 0, "r": 0}

    with scoring_file.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)

        for row in reader:
            expert_1 = row[1].strip()
            expert_2 = row[2].strip()

            if expert_1 in CLEAN_LABELS:
                expert_1_clean[expert_1] += 1

            if expert_2 in CLEAN_LABELS:
                expert_2_clean[expert_2] += 1

            if expert_1 not in KNOWN_LABELS or expert_2 not in KNOWN_LABELS:
                counts["unknown"] += 1

            elif expert_1 in ARTIFACT_LABELS or expert_2 in ARTIFACT_LABELS:
                counts["artifact"] += 1

            elif expert_1 != expert_2:
                counts["disagreement"] += 1

            else:
                counts["keep"] += 1
                kept_stages[expert_1] += 1

    return counts, kept_stages, expert_1_clean, expert_2_clean


COHORTS = ("A", "B", "D")

results = []

for cohort in COHORTS:
    scoring_dir = DATA_DIR / f"Cohort{cohort}" / "scorings"
    scoring_files = sorted(scoring_dir.glob("*.csv"))

    for scoring_file in scoring_files:
        counts, kept_stages, expert_1_clean, expert_2_clean = count_labels(
            scoring_file
        )

        results.append({
            "cohort": cohort,
            "recording": scoring_file.stem,
            "counts": counts,
            "kept_stages": kept_stages,
            "expert_1_clean": expert_1_clean,
            "expert_2_clean": expert_2_clean,
        })

for result in results:
    counts = result["counts"]
    total_epochs = sum(counts.values())
    keep_percentage = 100 * counts["keep"] / total_epochs

    print(
        f"{result['recording']}: "
        f"{counts['keep']} / {total_epochs} epochs kept "
        f"({keep_percentage:.2f}%)"
    )

print(f"Recordings processed: {len(results)}")

group_totals = {
    group: {
        "keep": 0,
        "artifact": 0,
        "disagreement": 0,
        "unknown": 0,
    }
    for group in (*COHORTS, "All")
}

for result in results:
    cohort = result["cohort"]

    for category, count in result["counts"].items():
        group_totals[cohort][category] += count
        group_totals["All"][category] += count

for group, counts in group_totals.items():
    total_epochs = sum(counts.values())

    print(f"\nGroup: {group} | Total epochs: {total_epochs}")

    for category, count in counts.items():
        percentage = 100 * count / total_epochs
        print(f"  {category}: {count} ({percentage:.2f}%)")


# ===========================Plotting=============================

# ==========================Per Cohort============================
groups = list(group_totals.keys())

category_names = {
    "keep": "Keep: same clean-stage",
    "artifact": "Artifact in either expert",
    "disagreement": "Clean-stage disagreement",
    "unknown": "Unknown label",
}

category_colors = {
    "keep": "#299b79",
    "artifact": "#df9852",
    "disagreement": "#8972bc",
    "unknown": "#cf5665",
}

fig, ax = plt.subplots(figsize=(10, 6))

bottom = [0.0] * len(groups)

for category, label in category_names.items():
    percentages = []

    for group in groups:
        counts = group_totals[group]
        total_epochs = sum(counts.values())
        percentage = 100 * counts[category] / total_epochs
        percentages.append(percentage)

    ax.bar(
        groups,
        percentages,
        bottom=bottom,
        label=label,
        color=category_colors[category],
    )

    bottom = [
        previous + current
        for previous, current in zip(bottom, percentages)
    ]

ax.set_title("SleepyRat A+B+D: label filtering")
ax.set_xlabel("Cohort")
ax.set_ylabel("Percentage of all epochs (%)")
ax.set_ylim(0, 100)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=2,
)

fig.tight_layout()

output_dir = PROJECT_ROOT / "results" / "label_review_ABD"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "cohort_retention.png"
fig.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\nPlot saved to: {output_file}")

# =========================Per Recording===========================
recording_names = [
    result["recording"]
    for result in results
]

fig, ax = plt.subplots(figsize=(13, 6))

bottom = [0.0] * len(results)

for category, label in category_names.items():
    percentages = []

    for result in results:
        counts = result["counts"]
        total_epochs = sum(counts.values())
        percentage = 100 * counts[category] / total_epochs
        percentages.append(percentage)

    ax.bar(
        recording_names,
        percentages,
        bottom=bottom,
        label=label,
        color=category_colors[category],
    )

    bottom = [
        previous + current
        for previous, current in zip(bottom, percentages)
    ]

for position, result in enumerate(results):
    counts = result["counts"]
    total_epochs = sum(counts.values())
    keep_percentage = 100 * counts["keep"] / total_epochs

    ax.text(
        position,
        keep_percentage / 2,
        f"{keep_percentage:.1f}%",
        ha="center",
        va="center",
        color="white",
        fontweight="bold",
        fontsize=9,
    )

ax.set_title("SleepyRat A+B+D: label filtering by recording")
ax.set_xlabel("Recording")
ax.set_ylabel("Percentage of all epochs (%)")
ax.set_ylim(0, 100)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=2,
)

fig.tight_layout()

output_file = output_dir / "recording_retention.png"
fig.savefig(output_file, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"Plot saved to: {output_file}")

# =========================per Sleep Stage===========================

stages = ("w", "n", "r")
stage_names = ("Wake", "NREM", "REM")
stage_colors = ("#408bb8", "#299b79", "#8972bc")

stage_totals = {
    key: {stage: 0 for stage in stages}
    for key in ("kept_stages", "expert_1_clean", "expert_2_clean")
}

for result in results:
    for key in stage_totals:
        for stage in stages:
            stage_totals[key][stage] += result[key][stage]

fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

expert_keys = ("expert_1_clean", "expert_2_clean")

for expert_number, (ax, expert_key) in enumerate(
    zip(axes, expert_keys),
    start=1,
):
    percentages = []

    for stage in stages:
        kept = stage_totals["kept_stages"][stage]
        reference_count = stage_totals[expert_key][stage]

        if reference_count == 0:
            raise ValueError(
                f"No clean '{stage}' labels for Expert {expert_number}"
            )

        percentage = 100 * kept / reference_count
        percentages.append(percentage)

    ax.bar(
        stage_names,
        percentages,
        color=stage_colors,
        width=0.6,
    )

    for position, stage in enumerate(stages):
        kept = stage_totals["kept_stages"][stage]
        reference_count = stage_totals[expert_key][stage]
        percentage = percentages[position]

        ax.text(
            position,
            percentage + 2,
            f"{percentage:.1f}%\n{kept:,} / {reference_count:,}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title(f"Expert {expert_number} as reference")
    ax.set_xlabel("Sleep stage")
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))

axes[0].set_ylabel("Retained / clean labels of reference expert (%)")

fig.suptitle("SleepyRat A+B+D: retention by sleep stage")

fig.tight_layout(rect=(0, 0.07, 1, 0.94))

output_file = output_dir / "stage_retention.png"
fig.savefig(output_file, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"Plot saved to: {output_file}")


# ========================Pie Chart of Retained Stages===========================
stage_counts = [
    stage_totals["kept_stages"][stage]
    for stage in stages
]

pie_labels = [
    f"{name}\n{count:,} epochs"
    for name, count in zip(stage_names, stage_counts)
]

fig, ax = plt.subplots(figsize=(8, 7))

ax.pie(
    stage_counts,
    labels=pie_labels,
    colors=stage_colors,
    autopct="%.2f%%",
    startangle=90,
    wedgeprops={"edgecolor": "white"},
)

ax.set_title(
    "SleepyRat A+B+D: retained epochs by sleep stage\n"
    "Only expert agreement: w/w, n/n, r/r"
)
ax.set_aspect("equal")

fig.tight_layout()

output_file = output_dir / "retained_stage_distribution.png"
fig.savefig(output_file, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"Plot saved to: {output_file}")