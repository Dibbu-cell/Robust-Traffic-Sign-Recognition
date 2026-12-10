
import os
import time
import random
import json

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True


# ============================================================
# Classification Metrics
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    num_classes=43
):

    precision, recall, f1, _ = (
        precision_recall_fscore_support(

            y_true,
            y_pred,

            labels=list(range(num_classes)),

            average="macro",

            zero_division=0
        )
    )

    return {

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(precision),

        "macro_recall": float(recall),

        "macro_f1": float(f1)
    }


# ============================================================
# Atomic Checkpoint Saving
# ============================================================

def atomic_torch_save(state, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        state,
        temporary_path
    )

    os.replace(
        temporary_path,
        path
    )


def atomic_json_save(data, path):

    path = Path(path)

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(temporary_path, "w") as f:

        json.dump(
            data,
            f,
            indent=4
        )

    os.replace(
        temporary_path,
        path
    )


# ============================================================
# Random Number Generator State
# ============================================================

def capture_rng_state():

    state = {

        "python": random.getstate(),

        "numpy": np.random.get_state(),

        "torch": torch.get_rng_state()
    }

    if torch.cuda.is_available():

        state["cuda"] = (
            torch.cuda.get_rng_state_all()
        )

    return state


def restore_rng_state(state):

    random.setstate(state["python"])

    np.random.set_state(state["numpy"])

    torch.set_rng_state(
        state["torch"].cpu()
    )

    if (
        torch.cuda.is_available()
        and "cuda" in state
    ):

        torch.cuda.set_rng_state_all(
            [s.cpu() for s in state["cuda"]]
        )


# ============================================================
# Single Training Epoch
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    device,
    use_amp=False,
    num_classes=43
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    all_predictions = []
    all_labels = []

    epoch_start = time.perf_counter()

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(

            device_type=device.type,

            dtype=torch.float16,

            enabled=use_amp
        ):

            logits = model(images)

            loss = criterion(
                logits,
                labels
            )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss"
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        batch_size = labels.size(0)

        total_loss += (
            loss.detach().item()
            * batch_size
        )

        total_samples += batch_size

        predictions = logits.detach().argmax(
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )

    metrics = calculate_metrics(

        all_labels,

        all_predictions,

        num_classes
    )

    metrics["loss"] = (
        total_loss / total_samples
    )

    metrics["samples"] = total_samples

    metrics["time_seconds"] = (
        time.perf_counter() - epoch_start
    )

    return metrics


# ============================================================
# Validation / Evaluation Epoch
# ============================================================

@torch.inference_mode()
def evaluate_model(
    model,
    loader,
    criterion,
    device,
    num_classes=43,
    return_predictions=False
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_predictions = []
    all_labels = []

    epoch_start = time.perf_counter()

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        # FP32 evaluation for consistency.

        logits = model(images)

        loss = criterion(
            logits,
            labels
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite evaluation loss"
            )

        batch_size = labels.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

        predictions = logits.argmax(
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )

    metrics = calculate_metrics(

        all_labels,

        all_predictions,

        num_classes
    )

    metrics["loss"] = (
        total_loss / total_samples
    )

    metrics["samples"] = total_samples

    metrics["time_seconds"] = (
        time.perf_counter() - epoch_start
    )

    if return_predictions:

        metrics["y_true"] = np.asarray(
            all_labels
        )

        metrics["y_pred"] = np.asarray(
            all_predictions
        )

    return metrics


# ============================================================
# Full Training Function
# ============================================================

def fit_model(
    model,
    experiment_name,
    train_loader_factory,
    val_loader,
    config,
    output_path,
    device,
    resume=True
):

    output_path = Path(output_path)

    device = torch.device(device)

    seed = config["seed"]

    set_seed(seed)

    experiment_path = (
        output_path / "training"
        / experiment_name
    )

    experiment_path.mkdir(
        parents=True,
        exist_ok=True
    )

    latest_path = (
        experiment_path / "latest.pth"
    )

    best_path = (
        experiment_path / "best.pth"
    )

    history_path = (
        experiment_path / "history.csv"
    )

    summary_path = (
        experiment_path / "summary.json"
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=config["learning_rate"],

        weight_decay=config["weight_decay"]
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="max",

            factor=config["scheduler_factor"],

            patience=config["scheduler_patience"],

            min_lr=config["min_lr"],

            threshold=config["min_delta"],

            threshold_mode="abs"
        )
    )

    use_amp = (

        config["mixed_precision"]

        and device.type == "cuda"
    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=use_amp
    )

    start_epoch = 1

    best_f1 = -1.0
    best_epoch = 0
    patience_reference = -1.0

    patience_counter = 0

    history = []

    training_finished = False

    # --------------------------------------------------------
    # Resume from last completed epoch
    # --------------------------------------------------------

    if resume and latest_path.exists():

        # Only load our own trusted checkpoints.
        # NumPy RNG state requires weights_only=False.

        checkpoint = torch.load(

            latest_path,

            map_location="cpu",

            weights_only=False
        )

        if checkpoint["config"] != config:

            raise ValueError(
                "Training configuration changed. "
                "Use a new experiment name."
            )

        if (
            checkpoint["experiment"]
            != experiment_name
        ):

            raise ValueError(
                "Experiment checkpoint mismatch"
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_f1 = checkpoint["best_f1"]

        best_epoch = checkpoint["best_epoch"]

        patience_reference = checkpoint[
            "patience_reference"
        ]

        patience_counter = checkpoint[
            "patience_counter"
        ]

        history = checkpoint["history"]

        training_finished = checkpoint[
            "training_finished"
        ]

        restore_rng_state(
            checkpoint["rng_state"]
        )

        print(
            f"Resuming {experiment_name} "
            f"from epoch {start_epoch}"
        )

    elif not resume and latest_path.exists():

        raise FileExistsError(
            "Existing experiment found. "
            "Use resume=True or a new name."
        )

    # --------------------------------------------------------
    # Epoch Loop
    # --------------------------------------------------------

    print("=" * 70)

    print("EXPERIMENT:", experiment_name)

    print("Device:", device)

    print("Mixed precision:", use_amp)

    print("=" * 70)

    if not training_finished:

        for epoch in range(

            start_epoch,

            config["max_epochs"] + 1
        ):

            # Fresh epoch-specific seeds make data order
            # and worker augmentation reproducible.

            epoch_seed = seed + epoch

            set_seed(epoch_seed)

            train_loader = train_loader_factory(
                epoch_seed
            )

            current_lr = optimizer.param_groups[0][
                "lr"
            ]

            train_metrics = train_one_epoch(

                model,
                train_loader,
                optimizer,
                criterion,
                scaler,
                device,
                use_amp,
                config["num_classes"]
            )

            val_metrics = evaluate_model(

                model,
                val_loader,
                criterion,
                device,
                config["num_classes"]
            )

            del train_loader

            val_f1 = val_metrics["macro_f1"]

            scheduler.step(val_f1)

            # Save the highest actual validation F1.

            improved = val_f1 > best_f1

            if improved:

                best_f1 = val_f1
                best_epoch = epoch

            # Separate significant improvement
            # criterion for early stopping.

            if (
                val_f1
                > patience_reference
                + config["min_delta"]
            ):

                patience_reference = val_f1

                patience_counter = 0

            else:

                patience_counter += 1

            record = {

                "epoch": epoch,

                "learning_rate": current_lr,

                "next_learning_rate":
                    optimizer.param_groups[0]["lr"]
            }

            for key, value in train_metrics.items():

                record[f"train_{key}"] = value

            for key, value in val_metrics.items():

                record[f"val_{key}"] = value

            history.append(record)

            early_stop = (

                patience_counter

                >= config[
                    "early_stopping_patience"
                ]
            )

            training_finished = (

                early_stop

                or epoch == config["max_epochs"]
            )

            # ------------------------------------------------
            # Save recovery checkpoint
            # ------------------------------------------------

            state = {

                "experiment": experiment_name,

                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "scheduler_state_dict":
                    scheduler.state_dict(),

                "scaler_state_dict":
                    scaler.state_dict(),

                "best_f1": best_f1,

                "best_epoch": best_epoch,

                "patience_reference":
                    patience_reference,

                "patience_counter":
                    patience_counter,

                "history": history,

                "config": config,

                "rng_state": capture_rng_state(),

                "training_finished":
                    training_finished
            }

            if improved:

                atomic_torch_save({

                    "experiment": experiment_name,

                    "epoch": epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "validation_metrics":
                        val_metrics,

                    "config": config,

                    "trained": True

                }, best_path)

            atomic_torch_save(
                state,
                latest_path
            )

            history_df = pd.DataFrame(history)

            history_df.to_csv(
                history_path,
                index=False
            )

            print(

                f"Epoch {epoch:02d}/"
                f"{config['max_epochs']} | "

                f"Train Loss: "
                f"{train_metrics['loss']:.4f} | "

                f"Train Acc: "
                f"{train_metrics['accuracy']:.4f} | "

                f"Val Loss: "
                f"{val_metrics['loss']:.4f} | "

                f"Val Acc: "
                f"{val_metrics['accuracy']:.4f} | "

                f"Val F1: {val_f1:.4f} | "

                f"LR: {current_lr:.2e} | "

                f"Time: "
                f"{train_metrics['time_seconds'] + val_metrics['time_seconds']:.1f}s"

                + (" | BEST" if improved else ""),

                flush=True
            )

            if early_stop:

                print(
                    "Early stopping triggered."
                )

                break

    # --------------------------------------------------------
    # Restore best validation model
    # --------------------------------------------------------

    best_checkpoint = torch.load(

        best_path,

        map_location="cpu",

        weights_only=True
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    model.eval()

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        history_path,
        index=False
    )

    summary = {

        "experiment": experiment_name,

        "epochs_completed": len(history),

        "best_epoch": best_epoch,

        "best_validation_macro_f1":
            best_f1,

        "best_validation_metrics":
            best_checkpoint[
                "validation_metrics"
            ],

        "training_finished":
            training_finished,

        "early_stopped":
            len(history) < config["max_epochs"],

        "total_epoch_compute_seconds":
            float(
                history_df[
                    "train_time_seconds"
                ].sum()

                + history_df[
                    "val_time_seconds"
                ].sum()
            ),

        "best_checkpoint":
            str(best_path)
    }

    atomic_json_save(
        summary,
        summary_path
    )

    print("=" * 70)

    print("TRAINING COMPLETED:", experiment_name)

    print("Best epoch:", best_epoch)

    print("Best validation macro F1:", best_f1)

    print("=" * 70)

    return model, history_df, summary
