import matplotlib.pyplot as plt

plt.switch_backend("TkAgg")


def visualize_batch_predictions(image, label, predictions, filename):
    fig, axes = plt.subplots(8, 3, figsize=(12, 12))
    for i in range(image.shape[0]):

        if i >= 8:  # Limit to first 8 images for visualization
            break
        axes[i, 0].imshow(image[i, 0].cpu().numpy() * 255, cmap="gray")
        axes[i, 0].set_title("Input Image")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(label[i, 0].cpu().numpy() * 255, cmap="gray")
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(predictions[i, 0].cpu().numpy() * 255, cmap="gray")
        axes[i, 2].set_title("Predicted Mask")
        axes[i, 2].axis("off")
    plt.tight_layout()
    plt.savefig(f"{filename}.png", dpi=300)
    plt.close()


def plot_training_curves(loss_history, lr_history):
    """
    Plots the training loss and learning rate over iterations.
    """

    plt.figure(figsize=(12, 6))

    # Plot loss history
    plt.subplot(1, 2, 1)
    plt.plot(loss_history, label="Validation Loss", color="blue")
    plt.title("Validation Loss Over Iterations")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.legend()

    # Plot learning rate history
    plt.subplot(1, 2, 2)
    plt.plot(lr_history, label="Learning Rate", color="orange")
    plt.title("Learning Rate Over Iterations")
    plt.xlabel("Iteration")
    plt.ylabel("Learning Rate")
    plt.legend()

    plt.tight_layout()
    plt.show()
