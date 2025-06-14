import argparse
import torchvision
import torch
from tqdm import tqdm
import torch.optim as optim
from torch.optim.lr_scheduler import CyclicLR
import lightning as L
from torch.utils.data import DataLoader
import pickle
import matplotlib.pyplot as plt

from cifar10 import CIFAR10QuickModel
import config


@torch.no_grad()
def eval(model, test_loader):
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for images, labels in test_loader:
        images, labels = images.cuda(), labels.cuda()
        outputs = model(images)
        loss = loss_fn(outputs, labels)

        total_loss += loss.item() * labels.size(0)
        _, predicted = outputs.max(1)
        total_correct += predicted.eq(labels).sum().item()
        total_samples += labels.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


def train(
    model,
    train_loader,
    test_loader,
    optimizer,
    scheduler,
    max_iter,
    eval_iters=1,
):
    loss_fn = torch.nn.CrossEntropyLoss()

    lr_history = []
    val_loss_history = []
    val_accuracy_history = []
    with tqdm(total=max_iter, desc="Training") as pbar:
        total_iters = 0
        while total_iters < max_iter:
            for i, (images, labels) in enumerate(train_loader):
                model.train()
                images, labels = images.cuda(), labels.cuda()
                optimizer.zero_grad()
                outputs = model(images)
                loss = loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()

                if scheduler:
                    scheduler.step()

                val_loss, val_acc = eval(model, test_loader)
                lr = optimizer.param_groups[0]["lr"]
                lr_history.append(lr)
                val_loss_history.append(val_loss)
                val_accuracy_history.append(val_acc)

                pbar.update(1)
                pbar.set_postfix(
                    {
                        "train_loss": loss.item(),
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "lr": lr,
                    }
                )

                total_iters += 1

    return {
        "lr_history": lr_history,
        "val_loss_history": val_loss_history,
        "val_accuracy_history": val_accuracy_history,
    }


def plot(result):

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(result["lr_history"])
    plt.title("Learning Rate History")
    plt.xlabel("Iteration")
    plt.ylabel("Learning Rate")

    plt.subplot(1, 3, 2)
    plt.plot(result["val_loss_history"])
    plt.title("Validation Loss History")
    plt.xlabel("Iteration")
    plt.ylabel("Validation Loss")

    plt.subplot(1, 3, 3)
    plt.plot(result["val_accuracy_history"])
    plt.title("Validation Accuracy History")
    plt.xlabel("Iteration")
    plt.ylabel("Validation Accuracy")

    plt.tight_layout()
    plt.show()


def main():
    print(f"Using device: {config.device}")
    parser = argparse.ArgumentParser(
        description="Train a model with cyclical learning rates"
    )
    parser.add_argument(
        "--base-lr", type=float, default=config.base_lr, help="Base learning rate"
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=config.momentum,
        help="Momentum for Nesterov optimizer",
    )
    parser.add_argument(
        "--weight-decay", type=float, default=config.weight_decay, help="Weight decay"
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=config.max_iter,
        help="Maximum number of iterations",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.batch_size,
        help="Batch size for training",
    )
    parser.add_argument(
        "--max-lr",
        type=float,
        default=config.max_lr,
        help="Maximum learning rate for cyclical learning rates",
    )
    parser.add_argument(
        "--step-size",
        type=int,
        default=config.step_size,
        help="Step size for cyclical learning rates",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["nesterov", "adamw"],
        help="Optimizer to use",
    )
    parser.add_argument(
        "--lr-policy",
        type=str,
        choices=["triangular", "fixed"],
        help="Learning rate policy to use",
    )

    args = parser.parse_args()
    model = CIFAR10QuickModel()

    match args.optimizer:
        case "nesterov":
            optimizer = optim.SGD(
                model.parameters(),
                lr=args.base_lr,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
            )
        case "adamw":
            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.base_lr,
                weight_decay=args.weight_decay,
            )
        case _:
            raise ValueError(f"Unknown optimizer: {args.optimizer}")

    match args.lr_policy:
        case "triangular":
            scheduler = CyclicLR(
                optimizer,
                base_lr=args.base_lr,
                max_lr=args.max_lr,
                step_size_up=args.step_size,
                mode="triangular",
            )
        case "fixed":
            scheduler = None
        case _:
            raise ValueError(f"Unknown learning rate policy: {args.lr_policy}")

    train_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=torchvision.transforms.ToTensor(),
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=torchvision.transforms.ToTensor(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=16,
        pin_memory=True if config.device == "cuda" else False,
        drop_last=True,
        prefetch_factor=args.batch_size * 4,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size * 3,
        shuffle=False,
        num_workers=12,
        pin_memory=True if config.device == "cuda" else False,
        persistent_workers=True,
    )

    model = model.to(config.device)

    result = train(
        model,
        train_loader,
        test_loader,
        optimizer,
        scheduler,
        args.max_iter,
    )

    # Save the result to a file
    with open("result.pkl", "wb") as f:
        pickle.dump(result, f)

    plot(result)


if __name__ == "__main__":
    main()
