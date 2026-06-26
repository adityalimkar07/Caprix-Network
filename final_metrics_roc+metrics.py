import os
import torch
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

# Import custom modules (assumes you have them)
from mixformer import MixFormer
import model_big
from rfm import *  # Import any additional components
from final import *
from sklearn.preprocessing import MinMaxScaler

# Set device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
gpu_id = 0 if torch.cuda.is_available() else -1  # For CapsuleNet compatibility

# Hyperparameters
epochs = 1
batch_size = 16

# Initialize ROC data globally for plotting
roc_data = {}

import matplotlib.pyplot as plt
import os

def get_metrics_at_threshold(fpr_list, tpr_list, thresholds, target_threshold):
    """
    Get interpolated FPR and TPR values for a specific threshold value.
    
    Parameters:
    -----------
    fpr_list : array-like
        List of false positive rates
    tpr_list : array-like
        List of true positive rates
    thresholds : array-like
        List of threshold values
    target_threshold : float
        The threshold value at which to find FPR and TPR
        
    Returns:
    --------
    tuple
        (fpr, tpr) values corresponding to the target threshold
    """
    # Handle edge cases
    if target_threshold >= thresholds[0]:
        return fpr_list[0], tpr_list[0]
    if target_threshold <= thresholds[-1]:
        return fpr_list[-1], tpr_list[-1]
    
    # Find the two closest threshold indices
    for i in range(len(thresholds)-1):
        if thresholds[i+1] <= target_threshold <= thresholds[i]:
            # Linear interpolation
            weight = (target_threshold - thresholds[i+1]) / (thresholds[i] - thresholds[i+1])
            
            fpr = fpr_list[i+1] + weight * (fpr_list[i] - fpr_list[i+1])
            tpr = tpr_list[i+1] + weight * (tpr_list[i] - tpr_list[i+1])
            
            return fpr, tpr


import os
import matplotlib.pyplot as plt

def plot_roc_curves(roc_data, output_path, x=None, y=None):
    """Plots ROC curves, marks the optimal threshold, and saves to a file.

    Args:
        roc_data (dict): A dictionary where keys are model names and values are tuples of (fpr, tpr, auc).
        output_path (str): Path to save the plot.
        x (float, optional): x-coordinate (False Positive Rate) of the optimal threshold to mark.
        y (float, optional): y-coordinate (True Positive Rate) of the optimal threshold to mark.
    """
    plt.figure(figsize=(10, 8))

    # Plot each ROC curve
    for model_name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.2f})")

    # Plot the random classifier (y = x line)
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random Classifier")

    # Highlight the optimal threshold if x and y are provided
    if x is not None and y is not None:
        plt.scatter(x, y, color='red', label=f"Optimal Threshold ", zorder=5)
        plt.text(x, y, "Optimal Threshold", color='red', fontsize=10, fontweight="bold", ha='right', va='bottom')

    # Customizing the x-axis and y-axis
    plt.xlabel("False Positive Rate", fontweight="bold", fontsize=12)
    plt.ylabel("True Positive Rate", fontweight="bold", fontsize=12)

    # Customizing the ticks on both axes
    plt.xticks(fontweight="bold", fontsize=10)
    plt.yticks(fontweight="bold", fontsize=10)

    # Adding title and legend
    plt.title("ROC Curves", fontweight="bold", fontsize=14)
    plt.legend()
    plt.grid()

    # Ensure the directory for output_path exists
    directory = os.path.dirname(output_path)
    if directory:  # Only create directories if the path has a directory
        os.makedirs(directory, exist_ok=True)

    # Save the plot
    plt.savefig(output_path)
    plt.close()

def hook_fn_mix(module, input, output):
    """Hook for capturing MixFormer output."""
    global mix_output
    mix_output = output.flatten(1)

def hook_fn_routing_layer(module, input, output):
    """Hook for capturing CapsuleNet routing output."""
    global routing_output_embedding
    routing_output_embedding = output.view(output.size(0), -1)

def main():
    global roc_data  # Ensure roc_data is accessible globally

    # Load datasets
    val_dataset = CustomDatasetWithDualTransforms(
        real_folder="D:/Hackathons/SPS/Codes/Compilation/valid/real",
        fake_folder="D:/Hackathons/SPS/Codes/Compilation/valid/fake",
        transform_rfmix=transform_rfmix,
        transform_capnet=transform_capnet
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    # Load models
    model_rfmix = MixFormer(num_classes=2).to(device)
    model_rfmix.load_state_dict(torch.load('weights/rfmix.pth', map_location=device))
    model_rfmix.eval()

    capnet = model_big.CapsuleNet(2, gpu_id).to(device)
    capnet.load_state_dict(torch.load("weights/capsule.pt", map_location=device))
    capnet.eval()

    # Register hooks
    hook1 = model_rfmix.pool.register_forward_hook(hook_fn_mix)
    hook2 = capnet.routing_stats.register_forward_hook(hook_fn_routing_layer)

    # Load ensemble model checkpoint
    checkpoint_path = "weights/caprixnetwork.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    ensemble_model = RFmix_Capsule_Ensemble().to(device)
    ensemble_model.load_state_dict(checkpoint['model_state_dict'])

    # Restore MinMaxScaler if available
    if 'minmax_scaler_min' in checkpoint:
        scaler = MinMaxScaler(feature_range=(-1, 1))
        scaler.data_min_ = torch.tensor(checkpoint['minmax_scaler_min']).numpy()
        scaler.data_max_ = torch.tensor(checkpoint['minmax_scaler_max']).numpy()
        scaler.data_range_ = torch.tensor(checkpoint['minmax_scaler_range']).numpy()
        scaler.scale_ = (scaler.feature_range[1] - scaler.feature_range[0]) / scaler.data_range_
        scaler.min_ = scaler.feature_range[0] - scaler.data_min_ * scaler.scale_
        ensemble_model.minmax_scaler = scaler

    ensemble_model.eval()

    # Initialize VggExtractor
    vgg_ext = model_big.VggExtractor().to(device)

    for epoch in range(epochs):
        all_val_labels = []
        all_val_predictions = []
        all_val_probs = []

        # Validation loop
        with torch.no_grad():
            for images_rfmix, images_capnet, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} - Validation'):
                images_rfmix, images_capnet, labels = images_rfmix.to(device), images_capnet.to(device), labels.to(device)

                # Get embeddings from MixFormer
                _ = model_rfmix(images_rfmix)
                mixformer_embedding = mix_output

                # Get embeddings from CapsuleNet
                x = vgg_ext(images_capnet)
                _, _ = capnet(x, random=False, dropout=0)
                capsnet_embedding = routing_output_embedding

                # Ensemble model prediction
                logits = ensemble_model(mixformer_embedding, capsnet_embedding)
                _, predicted = torch.max(logits, 1)

                # Store metrics
                all_val_labels.extend(labels.cpu().numpy())
                all_val_predictions.extend(predicted.cpu().numpy())
                all_val_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

        # Compute validation metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        val_accuracy = accuracy_score(all_val_labels, all_val_predictions)
        val_precision = precision_score(all_val_labels, all_val_predictions, average="weighted")
        val_recall = recall_score(all_val_labels, all_val_predictions, average="weighted")
        val_f1 = f1_score(all_val_labels, all_val_predictions, average="weighted")
        val_cm = confusion_matrix(all_val_labels, all_val_predictions)
        fpr, tpr, _ = roc_curve(all_val_labels, all_val_probs)
        auc = roc_auc_score(all_val_labels, all_val_probs)

        # Store ROC data
        roc_data["CapRixNetwork"] = (fpr, tpr, auc)

        # Save metrics to CSV
        metrics = {
            "Accuracy": [val_accuracy],
            "Precision": [val_precision],
            "Recall": [val_recall],
            "F1 Score": [val_f1],
            "AUC": [auc]
        }
        metrics_df = pd.DataFrame(metrics)
        metrics_df.to_csv("metrics.csv", index=False)

        print(f"Epoch {epoch+1}/{epochs} - Validation Metrics:")
        print(f"Accuracy: {val_accuracy:.4f}, Precision: {val_precision:.4f}, Recall: {val_recall:.4f}, F1 Score: {val_f1:.4f}, AUC: {auc:.4f}")
        print(f"Confusion Matrix:\n{val_cm}")

    # Remove hooks
    hook1.remove()
    hook2.remove()

    # Plot and save ROC curve
    plot_roc_curves(roc_data, "roc_curve.png", x1,y1)
    print("ROC curve saved to 'roc_curve.png'.")

if __name__ == "__main__":
    main()
