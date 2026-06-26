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
    model_rfmix.load_state_dict(torch.load('D:/Aptitude/SPCUP_FINAL/Hybrid/RFM + MF/F1.pth', map_location=device))
    model_rfmix.eval()

    capnet = model_big.CapsuleNet(2, gpu_id).to(device)
    capnet.load_state_dict(torch.load("D:/Aptitude/SPCUP_FINAL/Capsule/checkpoints/binary_faceforensicspp/capsule_12.pt", map_location=device))
    capnet.eval()

    # Register hooks
    hook1 = model_rfmix.pool.register_forward_hook(hook_fn_mix)
    hook2 = capnet.routing_stats.register_forward_hook(hook_fn_routing_layer)

    # Load the checkpoint
    checkpoint_path = "D:/Aptitude/SPCUP_FINAL/Submission_SPCUP/final_revised_model_epoch_1.pth"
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
        print('----------------------------------------')

    # Remove hooks at the end
    hook1.remove()
    hook2.remove()

if __name__ == "__main__":
    main()
