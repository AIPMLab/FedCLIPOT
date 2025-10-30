import os
import numpy as np
from sklearn.metrics import accuracy_score
from collections import defaultdict
import matplotlib.pyplot as plt

def plot_reliability_diagram(preds, confs, labels, n_bins=10, title=None, save_dir=None):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(confs, bins) - 1

    bin_acc = []
    bin_confidences = []
    for i in range(n_bins):
        in_bin = bin_indices == i
        if np.sum(in_bin) > 0:
            accuracy = np.mean(labels[in_bin] == preds[in_bin])
            mean_confidence = np.mean(confs[in_bin])
        else:
            accuracy = 0
            mean_confidence = 0
        bin_acc.append(accuracy)
        bin_confidences.append(mean_confidence)

    bin_acc = np.array(bin_acc)
    bin_confidences = np.array(bin_confidences)

    weights = np.histogram(confs, bins)[0] / len(confs)
    ece = np.sum(weights * np.abs(bin_confidences - bin_acc))

    # Plot
    delta = 1.0 / n_bins
    x = np.arange(0, 1, delta)
    mid = np.linspace(delta / 2, 1 - delta / 2, n_bins)
    error = np.abs(np.subtract(mid, bin_acc))

    plt.rcParams["font.family"] = "Times New Roman"
    # Size and axis limits
    plt.figure(figsize=(8, 8))
    plt.xlim(0, 1)
    plt.ylim(0, 1)  # Keep y-axis from 0 to 1

    # Plot grid
    plt.grid(color='tab:grey', linestyle=(0, (1, 5)), linewidth=1, zorder=0)

    # Plot bars and identity line
    plt.bar(x, bin_acc, color='b', width=delta, align='edge', edgecolor='k', zorder=5)  # Remove label for Outputs
    plt.bar(x, error, bottom=np.minimum(bin_acc, mid), color='mistyrose', alpha=0.5, width=delta, align='edge', edgecolor='r', hatch='/', zorder=10)  # Remove label for Gap
    ident = [0.0, 1.0]
    plt.plot(ident, ident, linestyle='--', color='tab:grey', zorder=15)

    # Add text labels above the plot (outside the y-axis range)
    plt.text(0.15, 1.02, 'Outputs', fontsize=37, color='b', ha='center', va='bottom', transform=plt.gca().transAxes,
             bbox=dict(boxstyle='round,pad=0.25', facecolor='blue', edgecolor='k', alpha=0.5))
    plt.text(0.43, 1.02, 'Gap', fontsize=37, color='r', ha='center', va='bottom', transform=plt.gca().transAxes,
             bbox=dict(boxstyle='round,pad=0.25', facecolor='mistyrose', edgecolor='r', alpha=0.5))
    plt.text(0.8, 1.02, f'ECE: {ece * 100:.2f}%', fontsize=37, color='black', ha='center', va='bottom', transform=plt.gca().transAxes,
             bbox=dict(boxstyle='round,pad=0.25', facecolor='wheat', edgecolor='orange', alpha=0.5))

    # Labels and legend
    plt.ylabel('Accuracy', fontsize=49)
    plt.xlabel('Confidence', fontsize=49)

    # Set tick label font size
    plt.tick_params(axis='both', which='major', labelsize=47)

    # Title
    if title is not None:
        plt.title(title, fontsize=20)

    plt.tight_layout()

    # Save figure
    if save_dir is not None:
        plt.savefig(save_dir, bbox_inches='tight')  # Ensure the text is not cut off

    return plt

def ECE(conf, pred, gt, conf_bin_num=10):
    """
    Expected Calibration Error

    Args:
        conf (numpy.ndarray): list of confidences
        pred (numpy.ndarray): list of predictions
        true (numpy.ndarray): list of true labels
        bin_size: (float): size of one bin (0,1)

    Returns:
        ece: expected calibration error
    """
    bins = np.linspace(0, 1, conf_bin_num + 1)
    bin_indices = np.digitize(conf, bins) - 1

    bin_acc = []
    bin_confidences = []
    for i in range(conf_bin_num):

        in_bin = bin_indices == i

        if np.sum(in_bin) > 0:
            accuracy = np.mean(gt[in_bin] == pred[in_bin])
            mean_confidence = np.mean(conf[in_bin])
        else:
            accuracy = 0
            mean_confidence = 0
        bin_acc.append(accuracy)
        bin_confidences.append(mean_confidence)

    bin_acc = np.array(bin_acc)
    bin_confidences = np.array(bin_confidences)

    weights = np.histogram(conf, bins)[0] / len(conf)
    ece = np.sum(weights * np.abs(bin_confidences - bin_acc)) # value, not percentage. so we have to multiply 100.

    return ece