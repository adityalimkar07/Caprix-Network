import torch
import model_big
from train_gpu3 import MixFormer
from final import *

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
gpu_id = 0 if torch.cuda.is_available() else -1
checkpoint_path = "D:/Aptitude/SPCUP_FINAL/Submission_SPCUP/final_revised_model_epoch_1.pth"
checkpoint = torch.load(checkpoint_path, map_location=device)

# Restore ensemble model
model = RFmix_Capsule_Ensemble().to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.rfmix_scale = checkpoint.get('rfmix_scale', 0.125)  # Default value as fallback

# Restore MinMaxScaler
if 'minmax_scaler_min' in checkpoint:
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.data_min_ = torch.tensor(checkpoint['minmax_scaler_min']).numpy()
    scaler.data_max_ = torch.tensor(checkpoint['minmax_scaler_max']).numpy()
    scaler.data_range_ = torch.tensor(checkpoint['minmax_scaler_range']).numpy()
        # Compute scale_ and min_
    scaler.scale_ = (scaler.feature_range[1] - scaler.feature_range[0]) / scaler.data_range_
    scaler.min_ = scaler.feature_range[0] - scaler.data_min_ * scaler.scale_
    model.minmax_scaler = scaler
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
non_trainable_params = total_params - trainable_params

print(f"Total parameters: {total_params}")
print(f"Trainable parameters: {trainable_params}")
print(f"Non-trainable parameters: {non_trainable_params}")