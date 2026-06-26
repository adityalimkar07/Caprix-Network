import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt

# Import the necessary model classes and components
from mixformer import MixFormer
import model_big
from rfm import *  # Import any additional components
from final import *
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
gpu_id = 0 if torch.cuda.is_available() else -1  # For CapsuleNet compatibility
epochs = 1
batch_size = 16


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
        plt.scatter(x, y, color='red', label="Optimal Threshold", marker='x', s=200, zorder=10)

    # Customizing the x-axis and y-axis
    plt.xlabel("False Positive Rate", fontweight="bold", fontsize=15)
    plt.ylabel("True Positive Rate", fontweight="bold", fontsize=15)

    # Customizing the ticks on both axes
    plt.xticks(fontweight="bold", fontsize=20)
    plt.yticks(fontweight="bold", fontsize=20)

    # Adding title and legend
    plt.title("ROC Curve", fontweight="bold", fontsize=20)
    plt.legend(fontsize=15)
    plt.grid()

    # Ensure the directory for output_path exists
    directory = os.path.dirname(output_path)
    if directory:  
        os.makedirs(directory, exist_ok=True)

    # Save the plot
    plt.savefig(output_path)
    plt.close()

def calculate_dcf(fpr, tpr, p_target=0.7, c_fa=1, c_fr=5): 
    frr = 1 - tpr  # FRR is 1 - TPR
    dcf = p_target * c_fr * frr + (1 - p_target) * c_fa * fpr
    return np.mean(dcf)  # Ensure this returns a scalar

def find_optimal_threshold(fpr, tpr, thresholds):
   
    # Calculate distances to the top-left corner (0, 1)
    distances = np.sqrt(fpr**2 + (1 - tpr)**2)

    # Find the index of the minimum distance
    optimal_index = np.argmin(distances)

    # Return the threshold and the minimum distance
    optimal_threshold = thresholds[optimal_index]
    min_distance = distances[optimal_index]

    return optimal_threshold, min_distance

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


def hook_fn_mix(module, input, output):
    global mix_output
    mix_output = output.flatten(1)

def hook_fn_routing_layer(module, input, output):
    global routing_output_embedding
    routing_output_embedding = output.view(output.size(0), -1)

def main():
    # Load datasets
    val_dataset = CustomDatasetWithDualTransforms(
        real_folder="D:/Hackathons/SPS/Codes/Compilation/valid/real",
        fake_folder="D:/Hackathons/SPS/Codes/Compilation/valid/fake",
        transform_rfmix=transform_rfmix,
        transform_capnet=transform_capnet
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    # Load Models
    model_rfmix = MixFormer(num_classes=2).to(device)
    model_rfmix.load_state_dict(torch.load('weights/rfmix.pth', map_location=device))
    model_rfmix.eval()

    capnet = model_big.CapsuleNet(2, gpu_id).to(device)
    capnet.load_state_dict(torch.load("weights/capsule.pt", map_location=device))
    capnet.eval()

    # Register hooks
    hook1 = model_rfmix.pool.register_forward_hook(hook_fn_mix)
    hook2 = capnet.routing_stats.register_forward_hook(hook_fn_routing_layer)

    # Load the checkpoint
    checkpoint_path = "weights/caprixnetwork.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Restore ensemble model
    ensemble_model = RFmix_Capsule_Ensemble().to(device)
    ensemble_model.load_state_dict(checkpoint['model_state_dict'])
    ensemble_model.rfmix_scale = checkpoint.get('rfmix_scale', 0.125)  # Default value as fallback

    # Restore MinMaxScaler
    if 'minmax_scaler_min' in checkpoint:
        scaler = MinMaxScaler(feature_range=(-1, 1))
        scaler.data_min_ = torch.tensor(checkpoint['minmax_scaler_min']).numpy()
        scaler.data_max_ = torch.tensor(checkpoint['minmax_scaler_max']).numpy()
        scaler.data_range_ = torch.tensor(checkpoint['minmax_scaler_range']).numpy()
         # Compute scale_ and min_
        scaler.scale_ = (scaler.feature_range[1] - scaler.feature_range[0]) / scaler.data_range_
        scaler.min_ = scaler.feature_range[0] - scaler.data_min_ * scaler.scale_
        ensemble_model.minmax_scaler = scaler

    ensemble_model.eval()

    # Initialize VggExtractor
    vgg_ext = model_big.VggExtractor().to(device)

    for epoch in range(epochs):
        # Validation
        ensemble_model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        all_val_labels = []
        all_val_predictions = []
        all_val_probs = []

        with torch.no_grad():
            for images_rfmix, images_capnet, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} - Validation'):
                images_rfmix, images_capnet, labels = images_rfmix.to(device), images_capnet.to(device), labels.to(device)

                # Get MixFormer embeddings
                _ = model_rfmix(images_rfmix)
                mixformer_embedding = mix_output

                # Get CapsuleNet embeddings
                x = vgg_ext(images_capnet)
                classes, class_ = capnet(x, random=False, dropout=0)
                capsnet_embedding = routing_output_embedding

                # Get ensemble predictions
                logits = ensemble_model(mixformer_embedding, capsnet_embedding)
                _, predicted = torch.max(logits, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                # Store metrics for later calculation
                all_val_labels.extend(labels.cpu().numpy())
                all_val_predictions.extend(predicted.cpu().numpy())
                all_val_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        val_accuracy = val_correct / val_total if val_total > 0 else 0

        # Compute metrics for validation
        val_accuracy, val_precision, val_recall, val_f1, val_auc, val_cm = compute_metrics(
            all_val_labels, all_val_predictions, all_val_probs)
        roc_data = {}
        print(f'Epoch {epoch+1}/{epochs} - Validation Metrics:')
        print(f'Val Loss: {avg_val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}')
        print(f'Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}')
        print(f'Val F1 Score: {val_f1:.4f}, Val AUC: {val_auc:.4f}')
        print(f'Val Confusion Matrix:\n{val_cm}')


        fpr, tpr, thresholds = roc_curve(all_val_labels, all_val_probs)
        optimal_threshold, min_distance = find_optimal_threshold(fpr, tpr, thresholds)
        dcf = calculate_dcf(fpr, tpr)
        auc = roc_auc_score(all_val_labels, all_val_probs)
        x1, y1 = get_metrics_at_threshold(fpr, tpr,thresholds, optimal_threshold)

        # Store ROC data
        roc_data["CapRixNetwork"] = (fpr, tpr, auc)

        print(f'Optimal Threshold: {optimal_threshold:.4f}')
        print(f'Minimum Distance: {min_distance:.4f}')
        print(f'DCF: {dcf:.4f}')

        print('----------------------------------------')
        plot_roc_curves(roc_data, "roc_curve.png",x1,y1)
        print("ROC curve saved to 'roc_curve.png'.")


    # Remove hooks at the end
    hook1.remove()
    hook2.remove()

if __name__ == "__main__":
    main()
