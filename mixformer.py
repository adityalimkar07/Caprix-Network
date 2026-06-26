from tqdm import tqdm
import torch
import torch.fft as fft
import torch
import torch.nn as nn
import torch.nn.functional as F
import GPUtil
import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np

# Assuming SRMConv2D, BayerConv2D, and FADModule are already defined as per your provided code
class SRMConv2D(nn.Module):
    def __init__(self, truncate_threshold = 5):
        super(SRMConv2D, self).__init__()
        # Define the three SRM filters as tensors (hardcoded based on the image)
        self.filters = torch.tensor([
            [
                [0,  0,  0,  0, 0],
                [0, -1,  2, -1, 0],
                [0,  2, -4,  2, 0],
                [0, -1,  2, -1, 0],
                [0,  0,  0,  0, 0],
            ],
            [
                [-1,  2, -2,  2, -1],
                [ 2, -6,  8, -6,  2],
                [-2,  8, -12, 8, -2],
                [ 2, -6,  8, -6,  2],
                [-1,  2, -2,  2, -1],
            ],
            [
                [0,  0,  0,  0, 0],
                [0,  0,  1, 0, 0],
                [0,  1, -2,  1, 0],
                [0,  0,  1, 0, 0],
                [0,  0,  0,  0, 0],
            ],
        ], dtype=torch.float32)  # Shape: (3, 5, 5)

        # Normalize the filters with their respective factors
        self.filters[0] /= 4.0
        self.filters[1] /= 12.0
        self.filters[2] /= 2.0

        # Add dimensions for batch processing and convolution
        self.filters = self.filters.unsqueeze(1)  # Shape: (3, 1, 5, 5)
        self.truncate_threshold = truncate_threshold

    def forward(self, x):
        # Apply each filter to its respective channel
        filters = self.filters.to(x.device)
        outputs = []
        for i in range(3):  # Assuming input has 3 channels (RGB)
            # Step 1: Apply SRM filter
            filtered = F.conv2d(
                x[:, i:i+1, :, :],  # Select the i-th channel
                filters[i:i+1],  # Use the corresponding SRM filter
                padding=2  # Preserve spatial dimensions
            )

            # Step 2: Model noise as the difference between original and filtered pixel values

            # Step 3: Truncate the noise values
            truncated_noise = torch.clamp(filtered, -self.truncate_threshold, self.truncate_threshold)

            # Step 4: Collect results for the channel
            outputs.append(truncated_noise)

        # Stack the outputs along the channel dimension
        return torch.cat(outputs, dim=1)

# Define BayerConv2D
class BayerConv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=2):
        super(BayerConv2D, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # Initialize weights with random values
        self.weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))

        # Bias (optional)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x):
        # Feedforward pass using standard convolution
        x = F.conv2d(x, self.weights, self.bias, self.stride, self.padding)
        return x

    def apply_constraints(self):
      with torch.no_grad():
        # Constraint 6: Temporarily set center weights to 0
        self.weights.data[:, :, 2, 2] = 0

        for k in range(self.out_channels):
            filter_weights = self.weights[k]
            filter_weights /= filter_weights.sum()
            self.weights[k][filter_weights != 2] = filter_weights[filter_weights != 2]

        self.weights.data[:, :, 2, 2] = -1

# Define FADModule
class FADModule(nn.Module):
    def __init__(self):
        super(FADModule, self).__init__()
        self.low_freq_ratio = 1 / 16
        self.mid_freq_ratio = 1 / 8
        # Note: High-frequency part covers the remaining spectrum.

    def dct2d(self, x):
        """Applies 2D Discrete Cosine Transform (DCT)."""
        return fft.fft2(x, norm='ortho')

    def idct2d(self, x):
        """Applies 2D Inverse Discrete Cosine Transform (IDCT)."""
        return fft.ifft2(x, norm='ortho').real

    def segment_frequencies(self, freq):
      """
      Segment frequencies based on their magnitude/power in the frequency spectrum.

      Args:
          freq (torch.Tensor): Frequency domain representation of the image

      Returns:
          Tuple of frequency components for low, mid, and high frequencies
      """
      # Compute magnitude of frequency coefficients
      freq_magnitude = torch.abs(freq)

      # Sort frequencies by magnitude to determine cutoff points
      sorted_magnitudes = freq_magnitude.flatten().sort().values

      # Calculate cutoff indices for low, mid, and high frequencies
      total_coeffs = sorted_magnitudes.numel()
      low_cutoff_idx = int(total_coeffs * self.low_freq_ratio)
      mid_cutoff_idx = int(total_coeffs * self.mid_freq_ratio)

      # Threshold values
      low_threshold = sorted_magnitudes[low_cutoff_idx]
      mid_threshold = sorted_magnitudes[mid_cutoff_idx]

      # Create masks based on frequency magnitude
      low_mask = freq_magnitude <= low_threshold
      mid_mask = (freq_magnitude > low_threshold) & (freq_magnitude <= mid_threshold)
      high_mask = freq_magnitude > mid_threshold

      # Apply masks to frequency domain representation
      low_freq = freq * low_mask
      mid_freq = freq * mid_mask
      high_freq = freq * high_mask

      return low_freq, mid_freq, high_freq

    def forward(self, x):
        """
        x: Input image tensor of shape (batch_size, channels, height, width).
        Returns:
            Tensor concatenating low, mid, and high-frequency images along the channel dimension.
        """
        batch_size, channels, height, width = x.size()
        transformed_parts = []

        for channel in range(channels):
            # Transform to frequency domain
            freq = self.dct2d(x[:, channel, :, :])

            # Segment into frequency bands
            low_freq, mid_freq, high_freq = self.segment_frequencies(freq)

            # Transform back to RGB domain
            low_rgb = self.idct2d(low_freq)
            mid_rgb = self.idct2d(mid_freq)
            high_rgb = self.idct2d(high_freq)

            # Stack parts for this channel
            transformed_parts.append(torch.stack([low_rgb, mid_rgb, high_rgb], dim=1))

        # Concatenate along the channel dimension
        return torch.cat(transformed_parts, dim=1)

class MultiFeatureExtraction(nn.Module):
    def __init__(self):
        super(MultiFeatureExtraction, self).__init__()

        # Conventional feature extraction using Conv2D
        self.semantic_conv = nn.Conv2d(3, 256, kernel_size=3, padding=1)

        # Noise feature extraction
        # SRMConv2D uses fixed SRM filters
        self.srm_layer = SRMConv2D()
        # BayerConv2D to adaptively learn noise features
        # BayerConv2D hyperparameters:
        # kernel_size = 5, padding = 2, out_channels = 3 (same as input channels to maintain consistency)
        self.bayer_layer = BayerConv2D(3, 3, kernel_size=5)

        # Frequency-aware decomposition
        self.fad_layer = FADModule()

    def forward(self, x):
        # Conventional features
        semantic_features = self.semantic_conv(x)  # Extract semantic features

        # Noise features
        srm_features = self.srm_layer(x)           # Fixed SRM filters for high-frequency noise
        bayer_features = self.bayer_layer(x)       # BayerConv2D for adaptive noise learning

        # Frequency domain features
        fad_features = self.fad_layer(x)           # FAD module for frequency decomposition

        # Concatenate all features
        hybrid_features = torch.cat(
            [semantic_features, srm_features, bayer_features, fad_features], dim=1
        )

        return hybrid_features


class InceptionTransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, depth=1, ch_ratio=2/3, cl_ratio=1/3):
        super(InceptionTransformerBlock, self).__init__()
        super(InceptionTransformerBlock, self).__init__()

        self.layers = nn.ModuleList([
            iFormerBlock(embed_dim, num_heads, mlp_ratio, ch_ratio=ch_ratio, cl_ratio=cl_ratio)
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class InceptionTransformer(nn.Module):
    def __init__(self, in_channels, num_classes, patch_size=4):
        super(InceptionTransformer, self).__init__()
        self.stage1 = nn.Sequential(
            PatchEmbedding(in_channels=in_channels, embed_dim=64, patch_size=patch_size),
            InceptionTransformerBlock(embed_dim=64, num_heads=4, mlp_ratio=4, depth=3, ch_ratio=2/3, cl_ratio=1/3),
        )
        self.stage2 = nn.Sequential(
            PatchEmbedding(in_channels=64, embed_dim=128, patch_size=patch_size),
            InceptionTransformerBlock(embed_dim=128, num_heads=8, mlp_ratio=4, depth=3, ch_ratio=1/2, cl_ratio=1/2),
        )
        self.stage3 = nn.Sequential(
            PatchEmbedding(in_channels=128, embed_dim=256, patch_size=patch_size),
            InceptionTransformerBlock(embed_dim=256, num_heads=16, mlp_ratio=4, depth=3, ch_ratio=3/10, cl_ratio=7/10),
        )
        self.stage4 = nn.Sequential(
            PatchEmbedding(in_channels=256, embed_dim=512, patch_size=patch_size),
            InceptionTransformerBlock(embed_dim=512, num_heads=32, mlp_ratio=4, depth=3, ch_ratio=1/12, cl_ratio=11/12),
        )
    def forward(self, x):
        batch_size = x.size(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # Expand CLS token

        # Example stage processing:
        x = self.stage1(x)
        x = torch.cat([cls_tokens, x], dim=1)  # Add CLS token to the sequence

        return x

# Modify HighFrequencyMixer to handle dimensions properly
class HighFrequencyMixer(nn.Module):
    def __init__(self, channels, input_size=56):  # 224/4 = 56 (after patch embedding)
        super(HighFrequencyMixer, self).__init__()
        self.channels = channels
        self.input_size = input_size
        
        # Calculate feature size after maxpool
        self.feature_size = (input_size // 2) ** 2 * (channels // 2)
        
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(self.feature_size, channels // 2)
        self.fc2 = nn.Linear(channels // 2, channels // 2)
        self.depthwise_conv = nn.Conv2d(channels // 2, channels // 2, kernel_size=3, padding=1, groups=channels // 2)

    def forward(self, x):
        B, C = x.shape[0], x.shape[1]
        xh1, xh2 = torch.chunk(x, 2, dim=1)
        
        # Process first half
        pooled = self.max_pool(xh1)
        yh1 = self.fc1(pooled.view(B, -1))
        yh1 = yh1.view(B, -1, 1, 1)
        
        # Process second half
        yh2 = self.depthwise_conv(xh2)
        yh2 = self.fc2(yh2.mean(dim=[2, 3])).view(B, -1, 1, 1)
        
        return torch.cat([yh1, yh2], dim=1)

# Modify LowFrequencyMixer
class LowFrequencyMixer(nn.Module):
    def __init__(self, channels):
        super(LowFrequencyMixer, self).__init__()
        self.channels = channels
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.attention = nn.MultiheadAttention(embed_dim=channels, num_heads=4, batch_first=True)
        self.fc = nn.Linear(channels, channels)

    def forward(self, x):
        B, C = x.shape[0], x.shape[1]
        # Global average pooling
        xl = self.avg_pool(x).view(B, C, -1).permute(0, 2, 1)
        # Self-attention
        xl, _ = self.attention(xl, xl, xl)
        # Process and reshape
        xl = self.fc(xl.squeeze(1)).view(B, C, 1, 1)
        return xl.expand(-1, -1, x.shape[2], x.shape[3])

# Modified InceptionTokenMixer
class InceptionTokenMixer(nn.Module):
    def __init__(self, channels, input_size=56):
        super(InceptionTokenMixer, self).__init__()
        self.high_freq_mixer = HighFrequencyMixer(channels, input_size)
        self.low_freq_mixer = LowFrequencyMixer(channels)
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU()
        )

    def forward(self, x):
        yh = self.high_freq_mixer(x)
        yl = self.low_freq_mixer(x)
        y = torch.cat([yh.expand(-1, -1, x.shape[2], x.shape[3]), 
                    yl], dim=1)
        return self.fusion(y)

# Modified iFormerBlock
class iFormerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, input_size=56):
        super(iFormerBlock, self).__init__()
        self.itm = InceptionTokenMixer(embed_dim, input_size)
        self.norm1 = nn.LayerNorm([embed_dim, input_size, input_size])
        self.norm2 = nn.LayerNorm([embed_dim, input_size, input_size])
        self.ffn = nn.Sequential(
            nn.Conv2d(embed_dim, int(embed_dim * mlp_ratio), 1),
            nn.ReLU(),
            nn.Conv2d(int(embed_dim * mlp_ratio), embed_dim, 1)
        )

    def forward(self, x):
        y = x + self.itm(self.norm1(x))
        return y + self.ffn(self.norm2(y))

# Modified PatchEmbedding
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size):
        super(PatchEmbedding, self).__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, 
                    stride=patch_size),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.proj(x)

# Modified MixFormer
class MixFormer(nn.Module):
    def __init__(self, num_classes):
        super(MixFormer, self).__init__()
        self.feature_extraction = MultiFeatureExtraction()
        
        # Calculate total input channels
        total_channels = 256 + 3 + 3 + 9  # semantic + srm + bayer + fad features
        
        # Dimension reduction
        self.dim_reduction = nn.Sequential(
            nn.Conv2d(total_channels, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        # Modified stages
        self.stage1 = nn.Sequential(
            PatchEmbedding(64, 128, patch_size=2),
            iFormerBlock(128, 4, input_size=112)  # 224/2 = 112
        )
        
        self.stage2 = nn.Sequential(
            PatchEmbedding(128, 256, patch_size=2),
            iFormerBlock(256, 8, input_size=56)  # 112/2 = 56
        )
        
        self.stage3 = nn.Sequential(
            PatchEmbedding(256, 512, patch_size=2),
            iFormerBlock(512, 16, input_size=28)  # 56/2 = 28
        )
        
        # Global pooling and classification head
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        # Extract and reduce features
        x = self.feature_extraction(x)
        x = self.dim_reduction(x)
        
        # Process through stages
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        
        # Global pooling and classification
        x = self.pool(x).flatten(1)
        return self.fc(x)
    
