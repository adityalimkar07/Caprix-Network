import torch
import torch.nn as nn
import torch.nn.functional as F
from pretrainedmodels import xception
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from torch import optim
from tqdm.auto import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score
import model_big
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

vgg_ext = model_big.VggExtractor()
capnet = model_big.CapsuleNet(2, device)
capnet.load_state_dict(torch.load('checkpoints/binary_faceforensicspp/capsule_12.pt', map_location=torch.device(device)))
capnet.eval()

model_rfm = xception(num_classes=2, pretrained=False).cuda()
model_rfm.load_state_dict(torch.load('D:/Aptitude/SPCUP_FINAL/RFM/rfm.pth', map_location=torch.device(device)))
model_rfm.eval()

def hook_fn_rfm(module, input, output):
    global rfm_output
    rfm_output = output
    
hook2 = model_rfm.bn4.register_forward_hook(hook_fn_rfm)

class RFM_Capsule_ensemble(nn.Module):
    def __init__(self):
        super(RFM_Capsule_ensemble, self).__init__()
        
        # Linear layer to reduce 2048 features to 512
        self.reduce_layer = nn.Linear(2048, 512)
        self.reduce_layer2 = nn.Linear(512, 8)
        
        # MLP for binary classification
        self.mlp = nn.Sequential(
            nn.Linear(8 + 8, 16), 
            nn.ReLU(),
            nn.Dropout(0.5),  # Optional regularization
            nn.Linear(16, 8),  
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(8, 2)  # Output size for binary classification
        )
        self.transform_rfm = ([transforms.Resize(256),transforms.RandomCrop(224),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(
        [0.5, 0.5, 0.5], [0.25, 0.25, 0.25])])
        
        self.transform_cap = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
    
    def forward(self, x):
        x1 = self.transform_cap(x)
        x2 = self.transform_rfm(x)
        x1 = vgg_ext(x1)
        classes, class_ = capnet(x, True, 0.05)
        classes_flattened = classes.view(classes.size(0), -1)
        outputs2 = model_rfm(x2)

        feature_2048 = nn.ReLU(inplace=True)(rfm_output)
        feature_2048 = F.adaptive_avg_pool2d(feature_2048, (1, 1))
        feature_2048 = feature_2048.view(feature_2048.size(0), -1)
        feature_512 = self.reduce_layer(feature_2048)
        reduced_feature = self.reduce_layer2(feature_512)

        combined_feature = torch.cat((reduced_feature, classes_flattened), dim=1)
        # Feed through the MLP
        output = self.mlp(combined_feature)
        return output



# Load datasets from separate train and val folders
train_dataset = datasets.ImageFolder(root="D:/Hackathons/SPS/Codes/Compilation/train", transform=None)
val_dataset = datasets.ImageFolder(root="D:/Hackathons/SPS/Codes/Compilation/valid1", transform=None)

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, pin_memory=True)

# Initialize the model
model = RFM_Capsule_ensemble()

# Define the loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

device = torch.device(device)  # Use GPU with ID 0
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
    model = model.to(device)
    print(f"Using device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print("Running...")
    best_f1 = 0.0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        all_train_labels = []
        all_train_preds = []

        # Training phase with loading bar
        print(f"Epoch {epoch+1}/{num_epochs}")
        with tqdm(total=len(train_loader), desc="Training", unit="batch") as pbar:
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)

                # Forward pass
                outputs = model(images)
                loss = criterion(outputs, labels)

                # Backward pass and optimization
                optimizer.zero_grad()
                loss.backward()

                optimizer.step()

                train_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                correct_train += (predicted == labels).sum().item()
                total_train += labels.size(0)

                # Collect labels and predictions for metrics
                all_train_labels.extend(labels.cpu().numpy())
                all_train_preds.extend(predicted.cpu().numpy())

                # Update progress bar
                pbar.update(1)

        train_accuracy = correct_train / total_train
        train_precision = precision_score(all_train_labels, all_train_preds, average='weighted')
        train_recall = recall_score(all_train_labels, all_train_preds, average='weighted')
        train_f1 = f1_score(all_train_labels, all_train_preds, average='weighted')

        # Validation phase
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        all_val_labels = []
        all_val_preds = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                correct_val += (predicted == labels).sum().item()
                total_val += labels.size(0)

                # Collect labels and predictions for metrics
                all_val_labels.extend(labels.to(device).tolist())
                all_val_preds.extend(predicted.to(device).tolist())

        val_accuracy = correct_val / total_val
        val_precision = precision_score(all_val_labels, all_val_preds, average='weighted')
        val_recall = recall_score(all_val_labels, all_val_preds, average='weighted')
        val_f1 = f1_score(all_val_labels, all_val_preds, average='weighted')

        # Save the best model
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), "best_rfm_capsule_ensemble.pth")

        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss/total_train:.4f}, Train Acc: {train_accuracy:.4f}, Train Precision: {train_precision:.4f}, Train Recall: {train_recall:.4f}, Train F1: {train_f1:.4f}, Val Loss: {val_loss/total_val:.4f}, Val Acc: {val_accuracy:.4f}, Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}, Val F1: {val_f1:.4f}")

        # GPU tracking
        if device.type == 'cuda':
            print(f"Allocated Memory: {torch.cuda.memory_allocated(device) / 1024**2:.2f} MB")
            print(f"Reserved Memory: {torch.cuda.memory_reserved(device) / 1024**2:.2f} MB")


# Main function
def main():
    train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10, device=device)

if __name__ == '__main__':
    main()