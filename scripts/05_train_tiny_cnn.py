from __future__ import annotations

import csv
import json
import random
import time
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset


DATA_PATH = Path("processed/wm811k_3class_16x16.npz")
SPLIT_PATH = Path("splits/fixed_splits_seed42.json")
RESULTS_DIR = Path("results/cnn")

SEED = 42
BATCH_SIZE = 16
MAX_EPOCHS = 80
PATIENCE = 12
LEARNING_RATE = 1e-3

FEW_SHOT_LEVELS = [5, 10, 20]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


class WaferDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        indices: list[int],
    ) -> None:
        self.images = torch.tensor(
            images[indices],
            dtype=torch.float32,
        )

        self.labels = torch.tensor(
            labels[indices],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]


class TinyCNN(nn.Module):
    def __init__(self, number_of_classes: int = 3) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=2,
                out_channels=8,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(
                in_channels=8,
                out_channels=16,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 32),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(32, number_of_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_function: nn.Module,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()

    total_loss = 0.0
    all_predictions: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = loss_function(logits, labels)

            total_loss += loss.item() * images.size(0)

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_labels.extend(
                labels.cpu().numpy().tolist()
            )

    average_loss = total_loss / len(loader.dataset)

    return (
        average_loss,
        np.asarray(all_labels),
        np.asarray(all_predictions),
    )


def train_one_level(
    samples_per_class: int,
    x: np.ndarray,
    y: np.ndarray,
    split_data: dict,
    class_names: list[str],
    device: torch.device,
) -> dict:
    print("\n" + "=" * 60)
    print(f"Đang train CNN với {samples_per_class} mẫu/class")
    print("=" * 60)

    train_indices = split_data["train_indices"][
        str(samples_per_class)
    ]

    validation_indices = split_data[
        "validation_indices"
    ]

    test_indices = split_data["test_indices"]

    train_dataset = WaferDataset(
        x,
        y,
        train_indices,
    )

    validation_dataset = WaferDataset(
        x,
        y,
        validation_indices,
    )

    test_dataset = WaferDataset(
        x,
        y,
        test_indices,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=min(BATCH_SIZE, len(train_dataset)),
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=64,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
    )

    model = TinyCNN(
        number_of_classes=len(class_names)
    ).to(device)

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    train_losses: list[float] = []
    validation_losses: list[float] = []

    start_time = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        total_train_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits = model(images)
            loss = loss_function(logits, labels)

            loss.backward()
            optimizer.step()

            total_train_loss += (
                loss.item() * images.size(0)
            )

        average_train_loss = (
            total_train_loss / len(train_dataset)
        )

        validation_loss, _, _ = evaluate(
            model,
            validation_loader,
            device,
            loss_function,
        )

        train_losses.append(average_train_loss)
        validation_losses.append(validation_loss)

        if (
            epoch == 1
            or epoch % 10 == 0
            or validation_loss < best_validation_loss
        ):
            print(
                f"Epoch {epoch:03d} | "
                f"train loss={average_train_loss:.4f} | "
                f"validation loss={validation_loss:.4f}"
            )

        if validation_loss < best_validation_loss - 1e-4:
            best_validation_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(
                f"Early stopping tại epoch {epoch}"
            )
            break

    training_time = time.perf_counter() - start_time

    if best_state is None:
        raise RuntimeError(
            "Không tìm được checkpoint tốt nhất."
        )

    model.load_state_dict(best_state)

    test_loss, test_labels, test_predictions = evaluate(
        model,
        test_loader,
        device,
        loss_function,
    )

    macro_f1 = f1_score(
        test_labels,
        test_predictions,
        average="macro",
        zero_division=0,
    )

    balanced_accuracy = balanced_accuracy_score(
        test_labels,
        test_predictions,
    )

    report = classification_report(
        test_labels,
        test_predictions,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    print("\nKết quả test:")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy:.4f}"
    )

    for class_name in class_names:
        print(
            f"Recall {class_name}: "
            f"{report[class_name]['recall']:.4f}"
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        model.state_dict(),
        RESULTS_DIR
        / f"tiny_cnn_{samples_per_class}shot.pt",
    )

    plot_losses(
        train_losses,
        validation_losses,
        samples_per_class,
    )

    plot_confusion_matrix(
        test_labels,
        test_predictions,
        class_names,
        samples_per_class,
    )

    return {
        "model": "TinyCNN",
        "samples_per_class": samples_per_class,
        "seed": SEED,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "center_recall": report["center"]["recall"],
        "edge_ring_recall": report[
            "edge-ring"
        ]["recall"],
        "scratch_recall": report[
            "scratch"
        ]["recall"],
        "test_loss": test_loss,
        "parameter_count": count_parameters(model),
        "training_time_seconds": training_time,
        "device": str(device),
    }


def plot_losses(
    train_losses: list[float],
    validation_losses: list[float],
    samples_per_class: int,
) -> None:
    figure = plt.figure(figsize=(7, 5))

    plt.plot(
        range(1, len(train_losses) + 1),
        train_losses,
        label="Train loss",
    )

    plt.plot(
        range(1, len(validation_losses) + 1),
        validation_losses,
        label="Validation loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(
        f"Tiny CNN — {samples_per_class} samples/class"
    )
    plt.legend()
    plt.tight_layout()

    figure.savefig(
        RESULTS_DIR
        / f"loss_{samples_per_class}shot.png",
        dpi=160,
    )

    plt.close(figure)


def plot_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: list[str],
    samples_per_class: int,
) -> None:
    matrix = confusion_matrix(
        labels,
        predictions,
    )

    figure = plt.figure(figsize=(6, 5))

    plt.imshow(matrix)
    plt.title(
        f"Confusion matrix — "
        f"{samples_per_class} samples/class"
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(
        range(len(class_names)),
        class_names,
        rotation=30,
    )
    plt.yticks(
        range(len(class_names)),
        class_names,
    )

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            plt.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
            )

    plt.tight_layout()

    figure.savefig(
        RESULTS_DIR
        / f"confusion_matrix_{samples_per_class}shot.png",
        dpi=160,
    )

    plt.close(figure)


def save_results(results: list[dict]) -> None:
    output_path = RESULTS_DIR / "cnn_results.csv"

    fieldnames = list(results[0].keys())

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nĐã lưu kết quả: {output_path}")


def plot_summary(results: list[dict]) -> None:
    samples = [
        result["samples_per_class"]
        for result in results
    ]

    macro_f1_scores = [
        result["macro_f1"]
        for result in results
    ]

    balanced_scores = [
        result["balanced_accuracy"]
        for result in results
    ]

    figure = plt.figure(figsize=(7, 5))

    plt.plot(
        samples,
        macro_f1_scores,
        marker="o",
        label="Macro F1",
    )

    plt.plot(
        samples,
        balanced_scores,
        marker="o",
        label="Balanced accuracy",
    )

    plt.xlabel("Training samples per class")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(samples)
    plt.title("Tiny CNN few-shot benchmark")
    plt.legend()
    plt.tight_layout()

    figure.savefig(
        RESULTS_DIR / "cnn_summary.png",
        dpi=160,
    )

    plt.close(figure)


def main() -> None:
    set_seed(SEED)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {DATA_PATH}"
        )

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {SPLIT_PATH}"
        )

    data = np.load(DATA_PATH)

    x = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)

    class_names = [
        str(name)
        for name in data["class_names"]
    ]

    with SPLIT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        split_data = json.load(file)

    device = choose_device()

    print(f"Device: {device}")
    print(f"X shape: {x.shape}")
    print(f"Classes: {class_names}")

    results = []

    for samples_per_class in FEW_SHOT_LEVELS:
        result = train_one_level(
            samples_per_class=samples_per_class,
            x=x,
            y=y,
            split_data=split_data,
            class_names=class_names,
            device=device,
        )

        results.append(result)

    save_results(results)
    plot_summary(results)

    print("\nHoàn thành Tiny CNN benchmark.")

    print("\nBảng tóm tắt:")

    for result in results:
        print(
            f"{result['samples_per_class']} samples/class | "
            f"Macro F1={result['macro_f1']:.4f} | "
            f"Balanced acc="
            f"{result['balanced_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
