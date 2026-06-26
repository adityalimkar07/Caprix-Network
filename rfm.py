from __future__ import print_function, division, absolute_import
import os
import PIL
from torchvision.datasets import VisionDataset
from torchvision import transforms
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
import torch
import numpy as np
import random
from sklearn.metrics import average_precision_score, accuracy_score, roc_curve, auc, f1_score
from pretrainedmodels import xception
from torch.optim import Adam, lr_scheduler
from mixformer import MixFormer
from tqdm.auto import tqdm
import time
import logging


# Define a custom VisionDataset
class CustomImageDataset(VisionDataset):
    def __init__(self, root, subfolder, transform=None, target_transform=None):
        super().__init__(root, transform=transform, target_transform=target_transform)
        self.image_paths = []
        self.labels = []

        folder_path = os.path.join(root, subfolder)
        if not os.path.isdir(folder_path):
            raise FileNotFoundError(f"Directory '{folder_path}' does not exist.")

        files = sorted(os.listdir(folder_path))
        for filename in files:
            file_path = os.path.join(folder_path, filename)
            if os.path.isfile(file_path) and file_path.lower().endswith(('.png', '.jpeg')):
                self.image_paths.append(file_path)
                # Assign label based on 'fake' or 'real' in subfolder path
                if 'fake' in subfolder.lower():
                    self.labels.append(0)  # 0 for fake
                elif 'real' in subfolder.lower():
                    self.labels.append(1)  # 1 for real
                else:
                    raise ValueError(f"Unknown subfolder category in '{subfolder}'. Expected 'fake' or 'real'.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        try:
            image = PIL.Image.open(img_path).convert('RGB')  # Ensure RGB format
        except Exception as e:
            logging.error(f"Error loading image {img_path}: {e}")
            # Return a default image or handle as per requirement
            image = PIL.Image.new('RGB', (224, 224), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        if self.target_transform:
            label = self.target_transform(label)

        return image, label

# Define transformations
def get_transforms():
    aug_train = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
    ])
    return aug_train

# DataLoader Definitions
def get_dataloaders(root_directory, batch_size=32, num_workers=4):
    aug_train = get_transforms()

    # Create Training Datasets
    trainsetfake = CustomImageDataset(root=root_directory, subfolder='train_fake/fake', transform=aug_train)
    trainsetreal = CustomImageDataset(root=root_directory, subfolder='train_real_aug', transform=aug_train)

    # Combine Training Datasets
    combined_trainset = ConcatDataset([trainsetfake, trainsetreal])

    # Calculate class weights for balanced sampling
    # Assuming label 0 for fake and 1 for real
    labels = trainsetfake.labels + trainsetreal.labels  # Combine labels from both datasets
    class_counts = np.bincount(labels)
    if len(class_counts) < 2:
        raise ValueError("Both classes (fake and real) must be present in the training data.")
    class_weights = 1. / class_counts
    samples_weights = class_weights[labels]

    # Create WeightedRandomSampler
    sampler = WeightedRandomSampler(samples_weights, len(samples_weights))

    # Create Training DataLoader
    traindataloader = DataLoader(
        combined_trainset, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, drop_last=True
    )

    # Create Validation Datasets
    validsetfake = CustomImageDataset(root=root_directory, subfolder='valid/fake', transform=aug_train)
    validsetreal = CustomImageDataset(root=root_directory, subfolder='valid/real', transform=aug_train)

    # Combine Validation Datasets
    combined_validset = ConcatDataset([validsetfake, validsetreal])

    # Check if validation datasets are non-empty
    if len(combined_validset) == 0:
        raise ValueError("Validation dataset is empty. Please check the 'valid/fake' and 'valid/real' folders.")

    # Create Validation DataLoader (No sampler, no shuffling)
    validdataloader = DataLoader(
        combined_validset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, drop_last=False
    )

    return traindataloader, validdataloader

# Seed Setup
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

# Setup Logging
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("training.log")
        ]
    )

# Data Prefetcher Class
class data_prefetcher():
    def __init__(self, loader):
        self.loader = iter(loader)
        self.stream = torch.cuda.Stream()
        self.preload()

    def preload(self):
        try:
            self.next_input, self.next_target = next(self.loader)
        except StopIteration:
            self.next_input = None
            self.next_target = None
            return
        with torch.cuda.stream(self.stream):
            self.next_input = self.next_input.cuda(non_blocking=True).float()
            self.next_target = self.next_target.cuda(non_blocking=True).long()

    def next(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        input = self.next_input
        target = self.next_target
        self.preload()
        return input, target

# Utility Functions
def l2_norm(input, axis=1):
    norm = torch.norm(input, 2, axis, True)
    output = torch.div(input, norm + 1e-8)
    return output

def cal_fam(model, inputs):
    model.zero_grad()
    inputs = inputs.detach().clone()
    inputs.requires_grad_()
    output = model(inputs)

    target = output[:, 1] - output[:, 0]
    target.backward(torch.ones(target.shape).cuda())
    fam = torch.abs(inputs.grad)
    fam = torch.max(fam, dim=1, keepdim=True)[0]
    return fam

def cal_normfam(model, inputs):
    fam = cal_fam(model, inputs)
    _, x, y = fam[0].shape
    fam = torch.nn.functional.interpolate(fam, (int(y / 2), int(x / 2)), mode='bilinear', align_corners=False)
    fam = torch.nn.functional.interpolate(fam, (y, x), mode='bilinear', align_corners=False)
    for i in range(len(fam)):
        fam[i] -= torch.min(fam[i])
        fam[i] /= torch.max(fam[i])
    return fam

def calRes(y_true_all, y_pred_all):
    y_true_all, y_pred_all = np.array(y_true_all.cpu()), np.array(y_pred_all.cpu())

    fprs, tprs, ths = roc_curve(
        y_true_all, y_pred_all, pos_label=1, drop_intermediate=False)

    acc = accuracy_score(y_true_all, np.where(y_pred_all >= 0.5, 1, 0)) * 100.

    ind = 0
    for fpr in fprs:
        if fpr > 1e-2:
            break
        ind += 1
    TPR_2 = tprs[ind - 1] if ind > 0 else 0.0

    ind = 0
    for fpr in fprs:
        if fpr > 1e-3:
            break
        ind += 1
    TPR_3 = tprs[ind - 1] if ind > 0 else 0.0

    ind = 0
    for fpr in fprs:
        if fpr > 1e-4:
            break
        ind += 1
    TPR_4 = tprs[ind - 1] if ind > 0 else 0.0

    ap = average_precision_score(y_true_all, y_pred_all)
    f1 = f1_score(y_true_all, np.where(y_pred_all >= 0.5, 1, 0))
    return ap, acc, auc(fprs, tprs), TPR_2, TPR_3, TPR_4, f1

def Eval(model, lossfunc, dtloader, total_validation_batches):
    model.eval()
    sumloss = 0.
    y_true_all = []
    y_pred_all = []
    batch_count = 0

    # Initialize tqdm progress bar for validation
    progress_bar = tqdm(total=total_validation_batches, desc="Validation", unit="batch")

    with torch.no_grad():
        for (j, batch) in enumerate(dtloader):
            x, y_true = batch
            if x is None or y_true is None:
                logging.warning(f"Batch {j} is empty or None.")
                progress_bar.update(1)  # Still count this as a processed batch
                continue
            x = x.cuda()
            y_true = y_true.cuda()

            y_pred = model.forward(x)

            loss = lossfunc(y_pred, y_true)
            sumloss += loss.item() * len(x)

            y_pred_softmax = torch.nn.functional.softmax(
                y_pred, dim=1)[:, 1].flatten()

            y_true_all.append(y_true)
            y_pred_all.append(y_pred_softmax)
            batch_count += 1

            # Update progress bar with current loss and average loss
            avg_loss = sumloss / (sumcnt := sum([len(y) for y in y_true_all]))
            progress_bar.set_postfix({
                "Loss": f"{loss.item():.5f}",
                "AvgLoss": f"{avg_loss:.5f}"
            })
            progress_bar.update(1)

    progress_bar.close()

    if batch_count == 0:
        logging.error("No batches were processed in Eval. Validation DataLoader might be empty.")
        return None, None, None

    try:
        y_true_all = torch.cat(y_true_all)
        y_pred_all = torch.cat(y_pred_all)
    except Exception as e:
        logging.error(f"Error concatenating tensors: {e}")
        return None, None, None

    return sumloss / len(y_true_all), y_true_all.detach(), y_pred_all.detach()

def train(model, optim, lossfunc, prefetcher, e, eH, eW,total_batches):
    sumcnt = 0
    sumloss = 0.0
    batchind = 0
    progress_bar = tqdm(total=total_batches, desc=f"Epoch {e+1}", unit="batch")

    while True:
        data, y_true = prefetcher.next()
        if data is None:
            break

        stime = time.time()
        sumcnt += len(data)

        ''' ↓ the implementation of RFM ↓ '''
        model.eval()
        fam = cal_fam(model, data)
        imgmask = torch.ones_like(fam)
        imgh = imgw = 224

        for i in range(len(fam)):
            maxind = np.argsort(fam[i].cpu().numpy().flatten())[::-1]
            pointcnt = 0
            for point in maxind:
                pointx = point // imgw
                pointy = point % imgw

                if imgmask[i][0][pointx][pointy] == 1:
                    maskh = random.randint(1, eH)
                    maskw = random.randint(1, eW)

                    sh = random.randint(1, maskh)
                    sw = random.randint(1, maskw)

                    top = max(pointx - sh, 0)
                    bot = min(pointx + (maskh - sh), imgh)
                    lef = max(pointy - sw, 0)
                    rig = min(pointy + (maskw - sw), imgw)

                    imgmask[i][:, top:bot, lef:rig] = torch.zeros_like(imgmask[i][:, top:bot, lef:rig])

                    pointcnt += 1
                    if pointcnt >= 3:
                        break

        data = imgmask * data + (1 - imgmask) * (torch.rand_like(data) * 2 - 1.)
        ''' ↑ the implementation of RFM ↑ '''

        model.train()
        y_pred = model(data)
        loss = lossfunc(y_pred, y_true)

        flood = (loss - 0.04).abs() + 0.04
        sumloss += loss.item() * len(data)

        optim.zero_grad()
        flood.backward()
        optim.step()

        batchind += 1
        elapsed_time = time.time() - stime

        progress_bar.set_postfix({
            "Loss": f"{loss.item():.5f}",
            "AvgLoss": f"{sumloss / sumcnt:.5f}",
            "LR": f"{optim.param_groups[0]['lr']:.6f}",
            "Time": f"{elapsed_time:.2f}s"
        })
        progress_bar.update(1)

    progress_bar.close()


    return sumloss / sumcnt

# Main Function
def main():
    # Setup Logging
    setup_logging()
    logging.info("Starting training process.")

    # Parameter Configuration (Directly Set Here)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    modelname = "xception"
    distributed = False
    upper = "xbase"  # Prefix used in save files

    eH = 120
    eW = 120

    batch_size = 32
    num_workers = 4
    logbatch = 3000
    savebatch = 30000
    seed = 5

    lr = 0.0002  # Learning rate

    pin_memory = False
    resume_model = None
    resume_optim = None

    save_model = True
    save_optim = False

    # Setup seed
    setup_seed(seed)

    # Print cudnn info
    logging.info(f"cudnn.version: {torch.backends.cudnn.version()} enabled: {torch.backends.cudnn.enabled} "
                 f"benchmark: {torch.backends.cudnn.benchmark} deterministic: {torch.backends.cudnn.deterministic}")

    MAX_TPR_4 = 0.0

    # Initialize Device
    device = torch.device(device)
    logging.info(f"Using device: {device}")

    # Create DataLoaders
    root_directory = '/home/monika/Documents/SP_CUP'  # Replace with your dataset root directory
    try:
        traindataloader, validdataloader = get_dataloaders(root_directory, batch_size, num_workers)
    except Exception as e:
        logging.error(f"Error creating DataLoaders: {e}")
        return

    # Quick Validation: Check DataLoader Sizes
    logging.info(f"Number of training batches: {len(traindataloader)}")
    logging.info(f"Number of validation batches: {len(validdataloader)}")

    if len(validdataloader) == 0:
        logging.error("Validation DataLoader is empty. Please check your validation dataset.")
        return

    # Test DataLoaders
    try:
        train_batch = next(iter(traindataloader))
        logging.info(f"Training Batch - Images: {train_batch[0].shape}, Labels: {train_batch[1].shape}")
    except Exception as e:
        logging.error(f"Error fetching training batch: {e}")

    try:
        valid_batch = next(iter(validdataloader))
        logging.info(f"Validation Batch - Images: {valid_batch[0].shape}, Labels: {valid_batch[1].shape}")
    except Exception as e:
        logging.error(f"Error fetching validation batch: {e}")

    # Initialize Model
    try:
        model = MixFormer(num_classes=2).to(device)
    except Exception as e:
        logging.error(f"Error initializing model: {e}")
        return

    if distributed:
        model = torch.nn.DataParallel(model)

    # Initialize Optimizer
    optim = Adam(model.parameters(), lr=lr, weight_decay=0)

    # Load Checkpoint if Exists
    if resume_model is not None and os.path.isfile(resume_model):
        try:
            model.load_state_dict(torch.load(resume_model))
            logging.info(f"Loaded model checkpoint from {resume_model}")
        except Exception as e:
            logging.error(f"Error loading model checkpoint: {e}")
    if resume_optim is not None and os.path.isfile(resume_optim):
        try:
            optim.load_state_dict(torch.load(resume_optim))
            logging.info(f"Loaded optimizer checkpoint from {resume_optim}")
        except Exception as e:
            logging.error(f"Error loading optimizer checkpoint: {e}")

    # Define Loss Function
    lossfunc = torch.nn.CrossEntropyLoss()

    logging.info("Model and optimizer initialized.")

    # Initialize Metrics
    best_auc = 0.0

    # Define Number of Epochs
    num_epochs = 10

    for e in range(num_epochs):

        logging.info(f"\n=== Epoch {e+1}/{num_epochs} ===")

        # Initialize Data Prefetcher (Using single prefetcher)
        prefetcher = data_prefetcher(traindataloader)

        # Calculate total batches
        total_batches = len(traindataloader)

        # Training Phase
        avg_train_loss = train(model, optim, lossfunc, prefetcher, e, eH, eW, total_batches)
        logging.info(f"Epoch {e+1} Training Loss: {avg_train_loss:.5f}")

        # Evaluation Phase

        total_validation_batches = len(validdataloader)
        eval_results = Eval(model, lossfunc, validdataloader, total_validation_batches)
        if eval_results[0] is None:
            logging.error("Evaluation failed. Skipping saving and proceeding to next epoch.")
            continue  # or break, based on your preference

        loss_valid, y_true_valid, y_pred_valid = eval_results
        ap, acc, AUC_val, TPR_2, TPR_3, TPR_4, f1 = calRes(y_true_valid, y_pred_valid)
        logging.info(f"Validation - AUC: {AUC_val:.6f}, ACC: {acc:.2f}%, F1: {f1:.6f}, "
                    f"TPR_2: {TPR_2:.6f}, TPR_3: {TPR_3:.6f}, TPR_4: {TPR_4:.6f}")



        # Save the Model if AUC Improves
        if AUC_val > best_auc and save_model:
            best_auc = AUC_val
            model_path = f"{upper}_best_auc_{best_auc:.4f}.pth"
            try:
                torch.save(model.state_dict(), model_path)
                logging.info(f"Saved best model to {model_path}")
            except Exception as e:
                logging.error(f"Error saving model: {e}")

        # Optionally, save optimizer state
        if save_optim:
            optim_path = f"{upper}_optimizer_epoch_{e+1}.pth"
            try:
                torch.save(optim.state_dict(), optim_path)
                logging.info(f"Saved optimizer state to {optim_path}")
            except Exception as e:
                logging.error(f"Error saving optimizer state: {e}")

    logging.info("\nTraining Completed.")

if __name__ == "__main__":
    main()
