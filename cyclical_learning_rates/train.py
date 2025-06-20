import torchvision
import torch
from tqdm import tqdm
import random
import numpy as np
import lightning as L
from torch.utils.data import DataLoader
import pickle
import matplotlib.pyplot as plt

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

                if total_iters % eval_iters == 0:
                    val_loss, val_acc = eval(model, test_loader)
                    lr = optimizer.param_groups[0]["lr"]
                    lr_history.append(lr)
                    val_loss_history.append(val_loss)
                    val_accuracy_history.append(val_acc)

                pbar.update(1)
                pbar.set_postfix(
                    {
                        "train_loss": loss.item(),
                        "val_loss": val_loss_history[-1],
                        "val_acc": val_accuracy_history[-1],
                        "lr": lr_history[-1],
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


def seed_everything(seed: int):
    """
    Set random seed for reproducibility.
    Args:
        seed (int): The seed value to set.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    L.seed_everything(seed)


def get_train_test_loaders(batch_size: int):
    train_dataset = torchvision.datasets.CIFAR10(
        root="../data",
        train=True,
        download=True,
        transform=torchvision.transforms.Compose(
            [
                torchvision.transforms.RandomHorizontalFlip(),
                torchvision.transforms.RandomVerticalFlip(),
                torchvision.transforms.ToTensor(),
            ]
        ),
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root="../data",
        train=False,
        download=True,
        transform=torchvision.transforms.ToTensor(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=16,
        pin_memory=True if config.device == "cuda" else False,
        drop_last=True,
        prefetch_factor=batch_size * 4,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * 3,
        shuffle=False,
        num_workers=12,
        pin_memory=True if config.device == "cuda" else False,
        persistent_workers=True,
    )

    return train_loader, test_loader


def trainer(
    model,
    batch_size,
    optimizer,
    scheduler,
    max_iters,
    eval_iters,
    experiment_name,
):
    model = model.to(config.device)
    train_loader, test_loader = get_train_test_loaders(batch_size)

    model = model.to(config.device)

    result = train(
        model,
        train_loader,
        test_loader,
        optimizer,
        scheduler,
        max_iter=max_iters,
        eval_iters=eval_iters,
    )

    # Save the result to a file
    with open(f"{experiment_name}_result.pkl", "wb") as f:
        pickle.dump(result, f)

    max_accuracy = max(result["val_accuracy_history"])
    max_accuracy_iter = result["val_accuracy_history"].index(max_accuracy)
    print(f"Max accuracy: {max_accuracy:.4f} at iteration {max_accuracy_iter}")
    plot(result)
