import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

# Import the necessary model classes and components
from mixformer import MixFormer
import model_big
from rfm import *  # Import any additional components
from final import *
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
gpu_id = 0 if torch.cuda.is_available() else -1  # For CapsuleNet compatibility
epochs = 1
batch_size = 16

def calculate_dcf(fpr, tpr, p_target=0.7, c_fa=1, c_fr=3): 
    frr = 1 - tpr  # FRR is 1 - TPR
    dcf = p_target * c_fr * frr + (1 - p_target) * c_fa * fpr
    return dcf, frr, fpr 


def find_optimal_threshold(fpr, tpr, thresholds):
   
    # Calculate distances to the top-left corner (0, 1)
    distances = np.sqrt(fpr*2 + (1 - tpr)*2)

    # Find the index of the minimum distance
    optimal_index = np.argmin(distances)

    # Return the threshold and the minimum distance
    optimal_threshold = thresholds[optimal_index]
    min_distance = distances[optimal_index]

    return optimal_threshold, min_distance


def hook_fn_mix(module, input, output):
    global mix_output
    mix_output = output.flatten(1)

def hook_fn_routing_layer(module, input, output):
    global routing_output_embedding
    routing_output_embedding = output.view(output.size(0), -1)


def plot_roc_curve(fpr, tpr, thresholds, optimal_threshold, min_distance):
    # Plot the ROC curve
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label="ROC curve (area = %0.2f)" % auc(fpr, tpr))
    plt.plot([0, 1], [0, 1], color="navy", linestyle="--")
    plt.scatter(fpr[thresholds == optimal_threshold], tpr[thresholds == optimal_threshold], color='red', marker='x', label="Optimal Threshold")
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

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
            
    # If we somehow didn't find it (shouldn't happen if thresholds are sorted)
    raise ValueError("Could not find appropriate threshold interval")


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

        print(f'Epoch {epoch+1}/{epochs} - Validation Metrics:')
        print(f'Val Loss: {avg_val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}')
        print(f'Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}')
        print(f'Val F1 Score: {val_f1:.4f}, Val AUC: {val_auc:.4f}')
        print(f'Val Confusion Matrix:\n{val_cm}')

        # Compute ROC curve and DCF
# Compute ROC curve and DCF
        fpr, tpr, thresholds = roc_curve(all_val_labels, all_val_probs)
        fnr = 1 - tpr

        # Find the EER (point where FPR equals FNR)
        eer_threshold_index = np.nanargmin(np.absolute(fnr - fpr))
        eer_threshold = thresholds[eer_threshold_index]
        eer = fpr[eer_threshold_index]

        # Compute metrics for the specified thresholds
        specified_thresholds = [0.0285,0.5]
        for threshold in specified_thresholds:
            fpr_at_threshold, tpr_at_threshold = get_metrics_at_threshold(fpr, tpr, thresholds, target_threshold=threshold)
            fnr_at_threshold = 1 - tpr_at_threshold
            eer_at_threshold = fpr_at_threshold if np.isclose(fpr_at_threshold, fnr_at_threshold, atol=1e-3) else None
            dcf,frr2,fpr2 = calculate_dcf(fpr_at_threshold, tpr_at_threshold)
            optimal_predictions = (np.array(all_val_probs) >= threshold).astype(int)
            optimal_f1 = f1_score(all_val_labels, optimal_predictions, average="weighted")
            print("DCF")
            print(dcf,frr2,fpr2)
            print(optimal_f1)
            print("Done")

            print(f"Threshold: {threshold:.4f}")
            print(f"FPR: {fpr_at_threshold:.4f}, TPR: {tpr_at_threshold:.4f}, FNR: {fnr_at_threshold:.4f}")
            print(f"EER at threshold {threshold:.4f}: {eer_at_threshold:.4f}" if eer_at_threshold is not None else "Not an EER point.")
            print("----------------------------------------")

        # Print the default EER calculated from the ROC curve
        print(f"EER (calculated from ROC): {eer:.4f} at threshold {eer_threshold:.4f}")

        optimal_threshold, min_distance = find_optimal_threshold(fpr, tpr, thresholds)
        optimal_threshold = 0.5
        fpr1, tpr1 = get_metrics_at_threshold(fpr,tpr,thresholds, target_threshold=optimal_threshold)
        dcf,fp, fr = calculate_dcf(fpr1, tpr1, p_target=0.7, c_fa=1, c_fr=1)
        print("Here")
        print(dcf) 
        dcf,fp, fr = calculate_dcf(fpr1, tpr1, p_target=0.7, c_fa=1, c_fr=2) 
        print("Here")
        print(dcf) 
        dcf,fp, fr = calculate_dcf(fpr1, tpr1, p_target=0.7, c_fa=1, c_fr=3)
        print("Here")
        print(dcf) 
        dcf,fp, fr = calculate_dcf(fpr1, tpr1, p_target=0.7, c_fa=1, c_fr=4)
        print("Here")
        print(dcf) 
        dcf,fp, fr = calculate_dcf(fpr1, tpr1, p_target=0.7, c_fa=1, c_fr=5)
        print("Here")
        print(dcf) 

        print(f'Optimal Threshold: {optimal_threshold:.4f}')
        print(f'Minimum Distance: {min_distance:.4f}')
        print(f'DCF: {dcf:.4f}')

        # Calculate metrics at the optimal threshold
        optimal_predictions = (np.array(all_val_probs) >= optimal_threshold).astype(int)
        optimal_accuracy = accuracy_score(all_val_labels, optimal_predictions)
        optimal_precision = precision_score(all_val_labels, optimal_predictions, average="weighted")
        optimal_recall = recall_score(all_val_labels, optimal_predictions, average="weighted")
        optimal_f1 = f1_score(all_val_labels, optimal_predictions, average="weighted")
        optimal_cm = confusion_matrix(all_val_labels, optimal_predictions)

        print(f'Optimal Precision: {optimal_precision:.4f}')
        print(f'Optimal Accuracy: {optimal_accuracy:.4f}')
        print(f'Optimal Recall: {optimal_recall:.4f}')
        print(f'Optimal F1 Score: {optimal_f1:.4f}')
        print(f'Optimal Confusion Matrix:\n{optimal_cm}')
        
        # Plot the ROC curve with the optimal threshold
        plot_roc_curve(fpr, tpr, thresholds, optimal_threshold, min_distance)

        print('----------------------------------------')

    # Remove hooks at the end
    hook1.remove()
    hook2.remove()

if __name__ == "__main__":
    main()
