import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import torch.nn.functional as F

# Import the necessary model classes and components
from mixformer import MixFormer
import model_big
from rfm import *  # Import any additional components
from final2 import *

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
gpu_id = 0 if torch.cuda.is_available() else -1  # For CapsuleNet compatibility
batch_size = 1  # Process one image at a time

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

    # Create lists to store results
    results = {
        'filename': [],
        'prediction_prob': [],
        'predicted_label': [],
        'actual_label': []
    }

    print("Processing images and collecting predictions...")
    
    with torch.no_grad():
        for idx, (images_rfmix, images_capnet, labels, filenames) in enumerate(val_loader):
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
            probabilities = F.softmax(logits, dim=1)

            # Get the probability for the fake class (class 0)
            fake_prob = 1 -  probabilities[0, 0].item()

            # Determine if the image is classified as fake or real
            predicted_label = 0 if fake_prob < 0.5 else 1  # If fake_prob < 0.5, it's fake (class 0), else real (class 1)

            # Store results
            results['filename'].append(filenames[0])   # Store the filename
            results['prediction_prob'].append(fake_prob)  # Store the probability for being fake
            results['predicted_label'].append(predicted_label)  # Store the predicted label (0 for fake, 1 for real)
            results['actual_label'].append(labels.item())  # Store the actual label

    # Create DataFrame and save to CSV
    df = pd.DataFrame(results)
    csv_path = 'predictions.csv'
    df.to_csv(csv_path, index=False)
    print(f"Predictions saved to {csv_path}")

    # Remove hooks at the end
    hook1.remove()
    hook2.remove()

if __name__ == "__main__":
    main()