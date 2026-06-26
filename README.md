# CapRixNetwork: A Unified Approach to Image Deepfake Detection

[![Paper Status](https://img.shields.io/badge/Status-Submitted%20to%20SPCup%202025%2C%20IEEE-blue.svg)](#)
[![Python](https://img.shields.io/badge/Python-3.8%2B-green.svg)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](#)

This repository contains the official implementation of **CapRixNetwork**, a state-of-the-art framework for Image Deepfake Detection developed for the **IEEE Signal Processing Cup (SPCup) 2025**.

---

## Authors & Affiliations

* **Mohd Imran Khan**<sup>1, †</sup> (Corresponding Author) — [idz228529@iitd.ac.in](mailto:idz228529@iitd.ac.in)
* **Syed Nabhan**<sup>2</sup> — [ph1221842@physics.iitd.ac.in](mailto:ph1221842@physics.iitd.ac.in)
* **Aditya Limkar**<sup>3</sup> — [ph1221853@physics.iitd.ac.in](mailto:ph1221853@physics.iitd.ac.in)
* **Trishan Singha Roy**<sup>4</sup> — [ee1230783@iitd.ac.in](mailto:ee1230783@iitd.ac.in)
* **Aditya Gupta**<sup>5</sup> — [cs1210554@cse.iitd.ac.in](mailto:cs1210554@cse.iitd.ac.in)
* **Monika Agrawal**<sup>6, ‡</sup> — [maggarwal@care.iitd.ernet.in](mailto:maggarwal@care.iitd.ernet.in)

<sup>1</sup> Centre for Sensors, Instrumentation and Cyber Physical System Engineering (SeNSE), IIT Delhi  
<sup>2, 3</sup> Department of Physics, IIT Delhi  
<sup>4</sup> Department of Electrical Engineering, IIT Delhi  
<sup>5</sup> Department of Computer Science, IIT Delhi  
<sup>6</sup> The Centre for Applied Research in Electronics (CARE), IIT Delhi  
<sup>†</sup> *Postgraduate (Tutor)* | <sup>‡</sup> *Team Supervisor*

---

## Abstract

**CapRixNetwork** introduces a unified, robust approach to image deepfake detection, leveraging **Representative Forgery Mining (RFM)**, **Mixformer**, and **Capsule Networks**. Trained on a highly imbalanced dataset, the system demonstrates robust performance in identifying real and fake images. Key innovations include specialized real-image augmentations, multi-domain feature extraction (spatial, noise, and frequency domains), normalized feature concatenation with variance scaling, and a multi-layer classifier. Experimental evaluations show a validation AUC of **0.9354**, an Equal Error Rate (EER) of **0.1135**, and a minimized Decision Cost Function (DCF) of **0.2870** at the optimal threshold of **0.0335**.

---

## Architecture Overview

CapRixNetwork integrates complementary features from two distinct models:

```mermaid
graph TD
    Input[Input Image] --> Aug[Data Augmentation for Real Images]
    Input --> RFM_Mix[RFM + Mixformer Sub-network]
    Input --> CapNet[Capsule Network Sub-network]
    
    RFM_Mix --> |512-dim Feature Vector| Norm1[Z-Score Normalization & Variance Scaling]
    CapNet --> |8-dim Routing Feature Vector| Norm2[Min-Max Normalization to -1, 1]
    
    Norm1 --> Concatenate[Concatenated Feature Vector 520-dim]
    Norm2 --> Concatenate
    
    Concatenate --> MLP[Multi-Layer Perceptron Classifier]
    MLP --> Output[Binary Classification: Real / Fake]
```

### 1. RFM + Mixformer (512 Features)
* **Representative Forgery Mining (RFM):** Forces the model to look beyond primary facial regions by occluding top-N sensitive regions, widening focus to discover subtle artifacts.
* **Mixformer:** Integrates spatial domain features, noise domain features (via SRM filters and Bayer-Conv2D), and frequency domain features (via DCT) using an Inception Transformer.

### 2. Capsule Network (8 Features)
* Utilizes a pre-trained VGG-Face backbone to extract low-level features.
* Employs vector capsules and dynamic routing to evaluate the hierarchical relationships and spatial configurations of facial features (e.g., eyes, nose, mouth), detecting structural inconsistencies.

### 3. Detector (MLP Classifier)
Fuses and classifies the combined embeddings:
1. **Z-Score Normalization** for Mixformer features.
2. **Min-Max Normalization** for Capsule routing features (scaled to $[-1, 1]$).
3. **Variance Scaling Factor (VSF):**
   $$\text{VSF} = \sqrt{\frac{d_{\text{Capsule}}}{d_{\text{RFM+Mixformer}}}} = \sqrt{\frac{8}{512}} = 0.125$$
4. **MLP Structure:** 520 $\rightarrow$ 384 (ReLU, BN, Dropout 0.4) $\rightarrow$ 256 (ReLU, BN, Dropout 0.4) $\rightarrow$ 192 (ReLU) $\rightarrow$ 128 (ReLU) $\rightarrow$ 64 (ReLU) $\rightarrow$ 2 (Output).

---

## Dataset & Augmentation

The original dataset comprised approximately **40,000 real images** and **220,000 fake images**. To combat class imbalance without altering the fundamental class semantics, data augmentations were applied **only to real images**:
* **Random Horizontal Flip**
* **Color Jitter** (Brightness, Contrast, Saturation, Hue)
* **Random Affine Transformations** (Rotation up to $20^\circ$, Shear up to $10^\circ$)

This increased the pool of real training samples to **~180,000**, resulting in a more balanced and robust dataset.

---

## Setup & Requirements

### Dependencies
* Python 3.8+
* PyTorch 1.13+ / 2.0+ & Torchvision
* Scikit-Learn
* Pandas, NumPy
* Pillow, Matplotlib, tqdm

### Project Directory Structure
```
CapRixNetwork/
├── checkpoints/             # Saved capsule weights and local models
├── databases/               # Training, validation, and test datasets
├── datascripts/             # Scripts for preprocessing FaceForensics++ classes
├── weights/                 # Main models weights (rfmix.pth, capsule.pt, caprixnetwork.pth)
├── mixformer.py             # MixFormer model definition
├── rfm.py                   # Representative Forgery Mining utility
├── model_big.py             # VGG-Face Extractor and Capsule Network code
├── trial_hybrid.py          # Initial hybrid model trainer
├── final.py                 # Final revised model trainer (features MinMax scaling, VSF)
├── final2.py                # Final training script storing file prediction metadata
├── final_metrics_roc+metrics.py  # Validation ROC & Metrics script
└── README.md
```

---

## Training & Running the Code

### 1. Training the Sub-networks
* **RFM + Mixformer:**
  * Trained with Cross-Entropy Loss and Adam optimizer (Learning Rate: $0.0002$) for 10 epochs (Batch Size: 16).
* **Capsule Network:**
  * Uses the VGG-Face extractor trained with Adam optimizer (Learning Rate: $0.0005$) for 25 epochs (Batch Size: 32).

### 2. Training the Ensemble Detector MLP
Execute the primary training script `final.py` to train the MLP classifier over concatenated, normalized, and variance-scaled embeddings:
```bash
python final.py
```
This script saves the best checkpoints to `weights/caprixnetwork.pth`.

### 3. Evaluating and Extracting Metrics
Run the evaluation script to calculate accuracy, precision, recall, F1, AUC, and EER:
```bash
python final_metrics_roc+metrics.py
```
This will output `metrics.csv` and generate the ROC curve plot `roc_curve.png`.

---

## Performance and Validation Results

### Optimal Threshold Selection
The optimal classification threshold was selected by finding the point on the ROC curve that minimizes the Euclidean distance to perfect classification $(0, 1)$:
$$\tau^* = \arg\min_{\tau} \sqrt{\text{FPR}(\tau)^2 + (1 - \text{TPR}(\tau))^2}$$
Using this method, the optimal decision threshold was determined to be **$\tau^* = 0.0335$**.

### Performance Metrics Comparison
Below is a comparison of validation performance under the default threshold ($\tau = 0.5$) and the optimal threshold ($\tau^* = 0.0335$):

| Metric | Threshold: 0.5 | Threshold: 0.0335 (Optimal) |
| :--- | :---: | :---: |
| **Validation Accuracy** | 0.8743 | **0.8877** |
| **Validation Precision** | 0.8807 | **0.8879** |
| **Validation Recall**| 0.8743 | **0.8877** |
| **Validation F1 Score** | 0.8739 | **0.8877** |
| **Detection Cost Function (DCF)** | 0.4134 | **0.2870** |
| **Validation AUC** | — | **0.9354** |
| **Equal Error Rate (EER)** | — | **0.1135** |

### Decision Cost Function (DCF) Analysis
The DCF is computed as:
$$\text{DCF} = P_{\text{target}} \cdot C_{\text{FR}} \cdot \text{FRR} + (1 - P_{\text{target}}) \cdot C_{\text{FA}} \cdot \text{FPR}$$
With real-world parameters set to $P_{\text{target}} = 0.7$, $C_{\text{FA}} = 1$, and $C_{\text{FR}} = 3$ (heavily penalizing false negatives):

| $C_{\text{FR}}$ | DCF ($P_{\text{target}} = 0.7$, $C_{\text{FA}} = 1$) |
| :---: | :---: |
| 1 | 0.1161 |
| 2 | 0.2016 |
| **3** | **0.2871** |
| 4 | 0.3725 |
| 5 | 0.4580 |

---

## Ablation Study

Validation metrics evaluated at threshold $= 0.5$ across different model architectures:

| Model | Accuracy | Precision | Recall | F1 Score | AUC | EER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Mixformer [4] | 0.776 | 0.815 | 0.776 | 0.769 | 0.884 | 0.198 |
| RFM + Mixformer | 0.813 | 0.826 | 0.813 | 0.811 | 0.906 | 0.193 |
| Capsule [5] | 0.866 | 0.869 | 0.866 | 0.865 | 0.920 | **0.100** |
| RFM + Capsule | 0.697 | 0.789 | 0.697 | 0.671 | 0.901 | 0.161 |
| **CapRixNetwork (Ours)** | **0.874** | **0.881** | **0.874** | **0.874** | **0.935** | 0.114 |

---

## System Performance & Execution Speed

Average testing time per image on target hardware: **0.0346 seconds**.
* **RAM:** 16 GB DDR6
* **Processor:** 12th Gen Intel Core i7-12700H @ 2.30GHz
* **GPU:** NVIDIA RTX 3050 Ti (4 GB GDDR6)

---

## Citations & References

If you find this work useful, please cite the respective literature:

1. M. Sharma and M. Kaur, "A review of deepfake technology: an emerging ai threat," *Soft Computing for Security Applications*, 2022.
2. C. Wang and W. Deng, "Representative forgery mining for fake face detection," *CVPR*, 2021.
3. Z. Yan, Y. Zhang, X. Yuan, S. Lyu, and B. Wu, "Deepfakebench: A comprehensive benchmark of deepfake detection," *NeurIPS*, 2023.
4. Y. Ding et al., "Multi-feature fusion based face forgery detection with local and global characteristics," *PLoS ONE*, 2024.
5. H. H. Nguyen, J. Yamagishi, and I. Echizen, "Use of a capsule network to detect fake images and videos," *arXiv:1910.12467*, 2019.
