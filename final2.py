import os
import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torch.autograd import Variable
from PIL import Image
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from train_gpu3 import MixFormer  # Assuming MixFormer is defined in train_gpu3
from train_gpu2 import *  # Import any additional components
import model_big  # Assuming VggExtractor and CapsuleNet are defined here
from torchvision.models import VGG19_Weights  # For removing warning
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import torch
from sklearn.preprocessing import MinMaxScaler

# Device Configuration
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
gpu_id = 0 if torch.cuda.is_available() else -1  # For CapsuleNet compatibility
epochs = 10
batch_size = 16

# Define Transforms
transform_rfmix = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
])

transform_capnet = transforms.Compose([
    transforms.Resize((265, 265)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

class CustomDatasetWithDualTransforms(Dataset):
    def __init__(self, real_folder, fake_folder, transform_rfmix, transform_capnet):
        self.image_paths = []
        self.labels = []
        self.filenames = []  # Added to store filenames

        # Load real images
        real_image_paths = [os.path.join(real_folder, fname) for fname in os.listdir(real_folder) if fname.endswith(('.png', '.jpg', '.jpeg'))]
        real_filenames = [os.path.basename(path) for path in real_image_paths]  # Get filenames
        self.image_paths.extend(real_image_paths)
        self.labels.extend([1] * len(real_image_paths))  # Label 1 for real images
        self.filenames.extend(real_filenames)  # Store filenames

        # Load fake images
        fake_image_paths = [os.path.join(fake_folder, fname) for fname in os.listdir(fake_folder) if fname.endswith(('.png', '.jpg', '.jpeg'))]
        fake_filenames = [os.path.basename(path) for path in fake_image_paths]  # Get filenames
        self.image_paths.extend(fake_image_paths)
        self.labels.extend([0] * len(fake_image_paths))  # Label 0 for fake images
        self.filenames.extend(fake_filenames)  # Store filenames

        self.transform_rfmix = transform_rfmix
        self.transform_capnet = transform_capnet

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        filename = self.filenames[idx]  # Get filename

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Apply transformations
        image_rfmix = self.transform_rfmix(image)
        image_capnet = self.transform_capnet(image)

        return image_rfmix, image_capnet, label, filename  # Return filename as fourth element


class RFmix_Capsule_Ensemble(nn.Module):
    def __init__(self):
        super(RFmix_Capsule_Ensemble, self).__init__()
        self.rfmix_standardization = nn.BatchNorm1d(512)  # For standardizing RFmix features
        self.rfmix_scale = 0.125  # Scaling factor for RFmix features
        
        # MinMaxScaler for CapsNet features will be initialized during forward pass
        self.minmax_scaler = None
        
        self.classifier = nn.Sequential(
            # First layer - dimension reduction
            nn.Linear(512 + 8, 384),  
            nn.ReLU(),
            nn.BatchNorm1d(384),  # Added BatchNorm to help with training stability
            nn.Dropout(0.4),
            
            # Second layer
            nn.Linear(384, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.4),
            
            # Third layer
            nn.Linear(256, 192),
            nn.ReLU(),
            nn.BatchNorm1d(192),
            nn.Dropout(0.4),
            
            # Fourth layer
            nn.Linear(192, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.4),
            
            # Fifth layer
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.4),
            
            # Output layer
            nn.Linear(64, 2)
        )

    def forward(self, mixformer_embedding, capsnet_embedding):
        # Standardize RFmix features using BatchNorm1d
        mixformer_standardized = self.rfmix_standardization(mixformer_embedding)
        
        # Apply scaling factor to RFmix features
        mixformer_scaled = mixformer_standardized * self.rfmix_scale
        
        # Apply MinMax scaling to CapsNet features
        if self.training:
            # During training, fit and transform
            if self.minmax_scaler is None:
                self.minmax_scaler = MinMaxScaler(feature_range=(-1, 1))
                capsnet_numpy = capsnet_embedding.detach().cpu().numpy()
                self.minmax_scaler.fit(capsnet_numpy)
            
            capsnet_numpy = capsnet_embedding.detach().cpu().numpy()
            capsnet_scaled_numpy = self.minmax_scaler.transform(capsnet_numpy)
            capsnet_scaled = torch.FloatTensor(capsnet_scaled_numpy).to(capsnet_embedding.device)
        else:
            # During evaluation, only transform
            if self.minmax_scaler is not None:
                capsnet_numpy = capsnet_embedding.detach().cpu().numpy()
                capsnet_scaled_numpy = self.minmax_scaler.transform(capsnet_numpy)
                capsnet_scaled = torch.FloatTensor(capsnet_scaled_numpy).to(capsnet_embedding.device)
            else:
                # Fallback if scaler hasn't been fitted
                capsnet_scaled = capsnet_embedding
        
        # Combine the scaled features
        combined_embedding = torch.cat((mixformer_scaled, capsnet_scaled), dim=1)
        return self.classifier(combined_embedding)

def hook_fn_mix(module, input, output):
    global mix_output
    mix_output = output.flatten(1)

def hook_fn_routing_layer(module, input, output):
    global routing_output_embedding
    routing_output_embedding = output.view(output.size(0), -1)

def compute_metrics(labels, predictions, probabilities):
    # Compute Accuracy
    accuracy = accuracy_score(labels, predictions)
    
    # Compute Precision, Recall, F1 Score
    precision = precision_score(labels, predictions, average="weighted")
    recall = recall_score(labels, predictions, average="weighted")
    f1 = f1_score(labels, predictions, average="weighted")
    
    # Compute AUC (Area Under the Curve)
    auc = roc_auc_score(labels, probabilities)
    
    # Compute Confusion Matrix
    cm = confusion_matrix(labels, predictions)
    
    return accuracy, precision, recall, f1, auc, cm

def main():
    # Load datasets
    train_dataset = CustomDatasetWithDualTransforms(
        real_folder="/home/monika/Documents/SP_CUP/train_real_aug",
        fake_folder="/home/monika/Documents/SP_CUP/train_fake/fake",
        transform_rfmix=transform_rfmix,
        transform_capnet=transform_capnet
    )

    val_dataset = CustomDatasetWithDualTransforms(
        real_folder="/home/monika/Documents/SP_CUP/valid/real",
        fake_folder="/home/monika/Documents/SP_CUP/valid/fake",
        transform_rfmix=transform_rfmix,
        transform_capnet=transform_capnet
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    # Load Models
    model_rfmix = MixFormer(num_classes=2).to(device)
    model_rfmix.load_state_dict(torch.load('/home/monika/Documents/Submission_SPCUP/F1.pth', map_location=device))
    model_rfmix.eval()

    capnet = model_big.CapsuleNet(2, gpu_id).to(device)
    capnet.load_state_dict(torch.load('/home/monika/Documents/SP_CUP/10th method/Capsule-Forensics-v2-master/checkpoints/binary_faceforensicspp/capsule_12.pt', map_location=device))
    capnet.eval()

    # Register hooks
    hook1 = model_rfmix.pool.register_forward_hook(hook_fn_mix)
    hook2 = capnet.routing_stats.register_forward_hook(hook_fn_routing_layer)

    # Initialize ensemble model
    ensemble_model = RFmix_Capsule_Ensemble().to(device)
    checkpoint_path = "/home/monika/Documents/Submission_SPCUP/final_revised_model_epoch_2.pth"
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



    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(ensemble_model.parameters(), lr=1e-4)

    # Create VggExtractor once
    vgg_ext = model_big.VggExtractor().to(device)

    # Training Loop
    for epoch in range(epochs):
        # Training
        ensemble_model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        all_train_labels = []
        all_train_predictions = []
        all_train_probs = []

        for images_rfmix, images_capnet, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} - Training'):
            images_rfmix, images_capnet, labels = images_rfmix.to(device), images_capnet.to(device), labels.to(device)

            with torch.no_grad():
                # Get MixFormer embeddings
                _ = model_rfmix(images_rfmix)
                mixformer_embedding = mix_output

                # Get CapsuleNet embeddings
                x = vgg_ext(images_capnet)
                classes, class_ = capnet(x, random=True, dropout=0.05)
                capsnet_embedding = routing_output_embedding

            # Get ensemble predictions
            logits = ensemble_model(mixformer_embedding, capsnet_embedding)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            # Store metrics for later calculation
            all_train_labels.extend(labels.cpu().numpy())
            all_train_predictions.extend(predicted.cpu().numpy())
            all_train_probs.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())

        avg_train_loss = train_loss / len(train_loader)
        train_accuracy = train_correct / train_total
        
        # Compute metrics for training
        train_accuracy, train_precision, train_recall, train_f1, train_auc, train_cm = compute_metrics(
            all_train_labels, all_train_predictions, all_train_probs)

        print(f'Epoch {epoch+1}/{epochs} - Training Metrics:')
        print(f'Train Loss: {avg_train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}')
        print(f'Train Precision: {train_precision:.4f}, Train Recall: {train_recall:.4f}')
        print(f'Train F1 Score: {train_f1:.4f}, Train AUC: {train_auc:.4f}')
        print(f'Train Confusion Matrix:\n{train_cm}')
        print('----------------------------------------')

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
                loss = criterion(logits, labels)

                val_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                # Store metrics for later calculation
                all_val_labels.extend(labels.cpu().numpy())
                all_val_predictions.extend(predicted.cpu().numpy())
                all_val_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = val_correct / val_total
        
        # Compute metrics for validation
        val_accuracy, val_precision, val_recall, val_f1, val_auc, val_cm = compute_metrics(
            all_val_labels, all_val_predictions, all_val_probs)

        print(f'Epoch {epoch+1}/{epochs} - Validation Metrics:')
        print(f'Val Loss: {avg_val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}')
        print(f'Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}')
        print(f'Val F1 Score: {val_f1:.4f}, Val AUC: {val_auc:.4f}')
        print(f'Val Confusion Matrix:\n{val_cm}')
        print('----------------------------------------')

        # Save model checkpoint
        checkpoint = {
            'model_state_dict': ensemble_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'rfmix_scale': ensemble_model.rfmix_scale,
            'current_epoch': epoch,
            'learning_rate': optimizer.param_groups[0]['lr'],
            'optimizer_type': type(optimizer).__name__,
            'model_architecture': "RFmix_Capsule_Ensemble",
            'classifier_layers': [512 + 8, 384, 256, 192, 128, 64, 2],
        }

        # Save MinMaxScaler state if available
        if ensemble_model.minmax_scaler is not None:
            checkpoint['minmax_scaler_min'] = ensemble_model.minmax_scaler.data_min_.tolist()
            checkpoint['minmax_scaler_max'] = ensemble_model.minmax_scaler.data_max_.tolist()
            checkpoint['minmax_scaler_range'] = ensemble_model.minmax_scaler.data_range_.tolist()

        # Save the checkpoint
        torch.save(checkpoint, f'final_revised_model_epoch_{epoch+1}.pth')



    # Remove hooks at the end
    hook1.remove()
    hook2.remove()

if __name__ == "__main__":
    main()