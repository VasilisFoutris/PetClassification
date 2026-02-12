"""Build clean notebook from scratch."""
import json
import uuid

def make_cell(cell_type, source):
    cell = {
        "cell_type": cell_type,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": source.split('\n') if isinstance(source, str) else source
    }
    # Fix: source should be list of strings with \n except last line
    lines = source.split('\n') if isinstance(source, str) else source
    cell["source"] = [l + '\n' for l in lines[:-1]] + [lines[-1]] if lines else []
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell

cells = []

# Cell 0: Title
cells.append(make_cell("markdown", """# Pet Breed Classification - Computer Vision 2025

Two alternative computer vision pipelines for pet breed classification:
- **(a) Neural Pipeline**: U-Net CNN with dual heads (segmentation + classification)
- **(b) Traditional Pipeline**: SIFT + Bag-of-Features + MLP
- **(c) Background Verification**: Replace backgrounds, re-evaluate
- **(d) Foreground-guided Vocabulary** (Optional)

**Dataset**: Oxford-IIIT Pet (6 breeds: Abyssinian, Bengal, Birman, Boxer, English Cocker Spaniel, German Shorthaired)"""))

# Cell 1: Setup header
cells.append(make_cell("markdown", "## 0. Setup and Imports"))

# Cell 2: Imports
cells.append(make_cell("code", """import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms.functional as TF
from torchvision import datasets
from PIL import Image
import copy
import time

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')"""))

# Cell 3: Data header
cells.append(make_cell("markdown", "## 1. Data Loading and Preparation"))

# Cell 4: Data download
cells.append(make_cell("code", """# Download Oxford-IIIT Pet dataset
trainval_raw = datasets.OxfordIIITPet(
    root='./data', split='trainval',
    target_types=('category', 'segmentation'),
    download=True
)
test_raw = datasets.OxfordIIITPet(
    root='./data', split='test',
    target_types=('category', 'segmentation'),
    download=True
)

print(f'Total trainval samples: {len(trainval_raw)}')
print(f'Total test samples: {len(test_raw)}')
print(f'Classes ({len(trainval_raw.classes)}): {trainval_raw.classes}')"""))

# Cell 5: Target breeds
cells.append(make_cell("code", """# Define the 6 target breeds
TARGET_BREEDS = ['Abyssinian', 'Bengal', 'Birman', 'Boxer',
                 'English Cocker Spaniel', 'German Shorthaired']

class_to_idx = trainval_raw.class_to_idx
print('Class to index mapping for target breeds:')
target_class_indices = {}
for breed in TARGET_BREEDS:
    idx = class_to_idx[breed]
    target_class_indices[breed] = idx
    print(f'  {breed}: {idx}')

target_idx_set = set(target_class_indices.values())

# Create new label mapping: original_idx -> 0..5
sorted_target_indices = sorted(target_class_indices.values())

idx_to_new = {}
new_to_name = {}
for i, orig_idx in enumerate(sorted_target_indices):
    idx_to_new[orig_idx] = i
    for breed, bidx in target_class_indices.items():
        if bidx == orig_idx:
            new_to_name[i] = breed
            break

print('\\nNew label mapping:')
for new_label in range(6):
    print(f'  {new_label}: {new_to_name[new_label]}')

CLASS_NAMES = [new_to_name[i] for i in range(6)]
NUM_CLASSES = 6"""))

# Cell 6: Filter indices
cells.append(make_cell("code", """# Filter indices for the 6 breeds
def filter_indices(dataset, target_idx_set):
    \"\"\"Return indices of samples belonging to target breeds.\"\"\"
    indices = []
    for i in range(len(dataset)):
        label = dataset._labels[i]
        if label in target_idx_set:
            indices.append(i)
    return indices

trainval_indices = filter_indices(trainval_raw, target_idx_set)
test_indices = filter_indices(test_raw, target_idx_set)

print(f'Filtered trainval samples: {len(trainval_indices)}')
print(f'Filtered test samples: {len(test_indices)}')

# Split trainval into train (80%) and val (20%) with fixed seed
rng = np.random.RandomState(SEED)
shuffled_trainval = np.array(trainval_indices)
rng.shuffle(shuffled_trainval)
split_point = int(0.8 * len(shuffled_trainval))
train_indices_global = shuffled_trainval[:split_point].tolist()
val_indices_global = shuffled_trainval[split_point:].tolist()

print(f'Train samples: {len(train_indices_global)}')
print(f'Val samples: {len(val_indices_global)}')
print(f'Test samples: {len(test_indices)}')

# Verify no overlap
assert len(set(train_indices_global) & set(val_indices_global)) == 0, 'Train/Val overlap!'
print('No overlap between train and val sets.')"""))

# Cell 7: PetDataset
cells.append(make_cell("code", """IMG_SIZE = 256

class PetDataset(Dataset):
    \"\"\"Custom dataset for the 6 target pet breeds with synchronized transforms.\"\"\"

    def __init__(self, base_dataset, indices, idx_to_new, img_size=256,
                 augment=False):
        self.base = base_dataset
        self.indices = indices
        self.idx_to_new = idx_to_new
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        img, (category, seg_mask) = self.base[real_idx]

        img = np.array(img)
        seg_mask = np.array(seg_mask)

        img = cv2.resize(img, (self.img_size, self.img_size),
                         interpolation=cv2.INTER_LINEAR)
        seg_mask = cv2.resize(seg_mask, (self.img_size, self.img_size),
                              interpolation=cv2.INTER_NEAREST)

        new_mask = np.zeros_like(seg_mask, dtype=np.int64)
        new_mask[seg_mask == 1] = 1   # foreground -> 1
        new_mask[seg_mask == 2] = 0   # background -> 0
        new_mask[seg_mask == 3] = 255 # border -> ignore

        label = self.idx_to_new[category]

        if self.augment:
            if np.random.rand() > 0.5:
                img = np.fliplr(img).copy()
                new_mask = np.fliplr(new_mask).copy()

        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)

        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = (img - mean) / std

        mask_tensor = torch.from_numpy(new_mask).long()
        label_tensor = torch.tensor(label, dtype=torch.long)

        return img, label_tensor, mask_tensor


# Create datasets
train_dataset = PetDataset(trainval_raw, train_indices_global, idx_to_new,
                           img_size=IMG_SIZE, augment=True)
val_dataset = PetDataset(trainval_raw, val_indices_global, idx_to_new,
                         img_size=IMG_SIZE, augment=False)
test_dataset = PetDataset(test_raw, test_indices, idx_to_new,
                          img_size=IMG_SIZE, augment=False)

print(f'Train dataset: {len(train_dataset)}')
print(f'Val dataset: {len(val_dataset)}')
print(f'Test dataset: {len(test_dataset)}')

BATCH_SIZE = 16
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=False)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=0, pin_memory=False)"""))

# Cell 8: Visualize samples
cells.append(make_cell("code", """# Visualize some samples with their masks
fig, axes = plt.subplots(3, 6, figsize=(18, 9))
fig.suptitle('Sample Images with Segmentation Masks', fontsize=14)

for i in range(6):
    img, label, mask = train_dataset[i * 10]

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_display = (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    mask_np = mask.numpy()

    axes[0, i].imshow(img_display)
    axes[0, i].set_title(f'{CLASS_NAMES[label.item()]}')
    axes[0, i].axis('off')

    mask_vis = np.zeros((*mask_np.shape, 3), dtype=np.float32)
    mask_vis[mask_np == 0] = [0.2, 0.2, 0.8]
    mask_vis[mask_np == 1] = [0.2, 0.8, 0.2]
    mask_vis[mask_np == 255] = [0.8, 0.2, 0.2]
    axes[1, i].imshow(mask_vis)
    axes[1, i].set_title('Mask')
    axes[1, i].axis('off')

    overlay = img_display.copy()
    fg_mask = (mask_np == 1).astype(np.float32)
    overlay = overlay * 0.6 + np.stack([np.zeros_like(fg_mask),
                                        fg_mask * 0.4,
                                        np.zeros_like(fg_mask)], axis=-1)
    axes[2, i].imshow(np.clip(overlay, 0, 1))
    axes[2, i].set_title('Overlay')
    axes[2, i].axis('off')

plt.tight_layout()
plt.savefig('samples_visualization.png', dpi=100, bbox_inches='tight')
plt.show()"""))

# Cell 9: Metrics header
cells.append(make_cell("markdown", """## 2. Evaluation Metrics (Manual Implementation)

Custom implementations of confusion matrix, CCR (accuracy), and mIoU."""))

# Cell 10: Metrics
cells.append(make_cell("code", """def compute_confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def compute_ccr(y_true, y_pred):
    correct = np.sum(y_true == y_pred)
    total = len(y_true)
    return correct / total if total > 0 else 0.0

def compute_miou(pred_masks, true_masks, num_seg_classes=2, ignore_index=255):
    intersection = np.zeros(num_seg_classes, dtype=np.int64)
    union = np.zeros(num_seg_classes, dtype=np.int64)
    for pred, true in zip(pred_masks, true_masks):
        valid = true != ignore_index
        pred_v = pred[valid]
        true_v = true[valid]
        for c in range(num_seg_classes):
            pred_c = (pred_v == c)
            true_c = (true_v == c)
            intersection[c] += np.sum(pred_c & true_c)
            union[c] += np.sum(pred_c | true_c)
    iou_per_class = np.zeros(num_seg_classes, dtype=np.float64)
    for c in range(num_seg_classes):
        if union[c] > 0:
            iou_per_class[c] = intersection[c] / union[c]
    return np.mean(iou_per_class), iou_per_class

def plot_confusion_matrix(cm, class_names, title='Confusion Matrix'):
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    tick_marks = np.arange(len(class_names))
    short_names = [n[:8] for n in class_names]
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(short_names, rotation=45, ha='right')
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(short_names)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    return fig

print('Evaluation metrics defined.')"""))

# Cell 11: Part a header
cells.append(make_cell("markdown", """---
## Part (a): Neural Pipeline - U-Net with Dual Heads

A simple U-Net encoder-decoder with skip connections, plus:
- **Segmentation head**: 2-class pixel-wise classification (foreground/background)
- **Classification head**: AdaptiveAvgPool2d(1) on bottleneck -> FC(6)
- **Combined loss**: lambda * CE_seg(ignore_index=255) + CE_cls"""))

# Cell 12: Model definition
cells.append(make_cell("code", """class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_rate=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        if dropout_rate > 0:
            layers.append(nn.Dropout2d(dropout_rate))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DualHeadUNet(nn.Module):
    def __init__(self, in_channels=3, num_seg_classes=2, num_cls_classes=6,
                 base_filters=32, dropout_rate=0.2):
        super().__init__()
        f = base_filters
        self.enc1 = ConvBlock(in_channels, f, dropout_rate)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(f, f*2, dropout_rate)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(f*2, f*4, dropout_rate)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(f*4, f*8, dropout_rate)
        self.cls_pool = nn.AdaptiveAvgPool2d(1)
        self.cls_fc = nn.Linear(f*8, num_cls_classes)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec3 = ConvBlock(f*8 + f*4, f*4, dropout_rate)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2 = ConvBlock(f*4 + f*2, f*2, dropout_rate)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1 = ConvBlock(f*2 + f, f, dropout_rate)
        self.seg_head = nn.Conv2d(f, num_seg_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        cls_feat = self.cls_pool(b).view(b.size(0), -1)
        cls_out = self.cls_fc(cls_feat)
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        seg_out = self.seg_head(d1)
        return cls_out, seg_out

# Test model
model_test = DualHeadUNet()
dummy = torch.randn(2, 3, 256, 256)
cls_out, seg_out = model_test(dummy)
print(f'Classification output shape: {cls_out.shape}')
print(f'Segmentation output shape: {seg_out.shape}')
total_params = sum(p.numel() for p in model_test.parameters())
print(f'Total parameters: {total_params:,}')
del model_test"""))

# Cell 13: Train/eval functions
cells.append(make_cell("code", """def train_unet_one_epoch(model, loader, optimizer, seg_criterion,
                         cls_criterion, lam, device):
    model.train()
    total_loss = 0.0; total_cls_correct = 0; total_samples = 0
    for imgs, labels, masks in loader:
        imgs, labels, masks = imgs.to(device), labels.to(device), masks.to(device)
        optimizer.zero_grad()
        cls_out, seg_out = model(imgs)
        loss = lam * seg_criterion(seg_out, masks) + cls_criterion(cls_out, labels)
        loss.backward(); optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        total_cls_correct += (cls_out.argmax(1) == labels).sum().item()
        total_samples += imgs.size(0)
    return total_loss / total_samples, total_cls_correct / total_samples

@torch.no_grad()
def evaluate_unet(model, loader, seg_criterion, cls_criterion, lam, device):
    model.eval()
    total_loss = 0.0; total_cls_correct = 0; total_samples = 0
    all_cls_true = []; all_cls_pred = []; all_seg_true = []; all_seg_pred = []
    for imgs, labels, masks in loader:
        imgs, labels, masks = imgs.to(device), labels.to(device), masks.to(device)
        cls_out, seg_out = model(imgs)
        loss = lam * seg_criterion(seg_out, masks) + cls_criterion(cls_out, labels)
        total_loss += loss.item() * imgs.size(0)
        cls_preds = cls_out.argmax(1)
        total_cls_correct += (cls_preds == labels).sum().item()
        total_samples += imgs.size(0)
        all_cls_true.append(labels.cpu().numpy())
        all_cls_pred.append(cls_preds.cpu().numpy())
        all_seg_true.append(masks.cpu().numpy())
        all_seg_pred.append(seg_out.argmax(1).cpu().numpy())
    return (total_loss / total_samples, total_cls_correct / total_samples,
            np.concatenate(all_cls_true), np.concatenate(all_cls_pred),
            np.concatenate(all_seg_true), np.concatenate(all_seg_pred))

print('Training and evaluation functions defined.')"""))

# Cell 14: Skip training - load model
cells.append(make_cell("code", """# SKIP TRAINING - Load pre-trained model from disk
# (Training was completed previously and took ~2 hours on CPU)
LAMBDA_VALUES = [0.5, 1.0, 2.0]
MAX_EPOCHS = 30
PATIENCE = 5
WEIGHT_DECAY = 1e-4
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.2

# Load pre-trained best model (best lambda=2.0 from previous training run)
best_lambda = 2.0
best_val_acc = 0.4583

model_path = 'unet_best_model.pth'
assert os.path.exists(model_path), f'Pre-trained model not found at {model_path}!'
best_model_state = torch.load(model_path, map_location=device, weights_only=True)

print(f'Loaded pre-trained U-Net model from {model_path}')
print(f'Best lambda: {best_lambda}, Best val acc: {best_val_acc:.4f}')
print('(Training skipped - using saved weights from previous run)')"""))

# Cell 15: Display training curves
cells.append(make_cell("code", """# Display pre-saved training curves
from IPython.display import Image as IPImage, display

curves_path = 'unet_training_curves.png'
if os.path.exists(curves_path):
    print(f'U-Net Training Curves (Best lambda={best_lambda})')
    display(IPImage(filename=curves_path))
else:
    print('Training curves image not found.')"""))

# Cell 16: Test evaluation
cells.append(make_cell("code", """# Final evaluation on TEST set with best model
print(f'Evaluating best U-Net model (lambda={best_lambda}) on TEST set...')

unet_model = DualHeadUNet(base_filters=32, dropout_rate=DROPOUT_RATE).to(device)
unet_model.load_state_dict(best_model_state)

seg_criterion = nn.CrossEntropyLoss(ignore_index=255)
cls_criterion = nn.CrossEntropyLoss()

test_result = evaluate_unet(
    unet_model, test_loader, seg_criterion, cls_criterion, best_lambda, device
)
test_loss, test_cls_acc, cls_true, cls_pred, seg_true, seg_pred = test_result

cnn_ccr = compute_ccr(cls_true, cls_pred)
cnn_cm = compute_confusion_matrix(cls_true, cls_pred, NUM_CLASSES)

print(f'\\nCNN Classification Results on Test Set:')
print(f'  CCR (Accuracy): {cnn_ccr:.4f}')
print(f'  Confusion Matrix:')
print(cnn_cm)

fig = plot_confusion_matrix(cnn_cm, CLASS_NAMES, title='U-Net Classification - Test Set')
plt.savefig('unet_confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.show()

cnn_miou, cnn_iou_per_class = compute_miou(seg_pred, seg_true, num_seg_classes=2, ignore_index=255)
print(f'\\nCNN Segmentation Results on Test Set:')
print(f'  IoU Background: {cnn_iou_per_class[0]:.4f}')
print(f'  IoU Foreground: {cnn_iou_per_class[1]:.4f}')
print(f'  mIoU: {cnn_miou:.4f}')"""))

# Cell 17: Qualitative segmentation
cells.append(make_cell("code", """# Qualitative segmentation visualization
unet_model.eval()
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
fig.suptitle('U-Net Segmentation: Qualitative Results on Test Images', fontsize=14)

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

for col, si in enumerate([0, len(test_dataset)//6, len(test_dataset)//3, len(test_dataset)//2]):
    img, label, mask = test_dataset[si]
    with torch.no_grad():
        cls_out, seg_out = unet_model(img.unsqueeze(0).to(device))
    pred_mask = seg_out.argmax(1).squeeze().cpu().numpy()
    pred_cls = cls_out.argmax(1).item()
    img_display = (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    mask_np = mask.numpy()

    axes[0, col].imshow(img_display)
    axes[0, col].set_title(f'True: {CLASS_NAMES[label.item()]}\\nPred: {CLASS_NAMES[pred_cls]}')
    axes[0, col].axis('off')

    gt_vis = np.zeros((*mask_np.shape, 3), dtype=np.float32)
    gt_vis[mask_np == 0] = [0.2, 0.2, 0.8]
    gt_vis[mask_np == 1] = [0.2, 0.8, 0.2]
    gt_vis[mask_np == 255] = [0.8, 0.2, 0.2]
    axes[1, col].imshow(gt_vis); axes[1, col].set_title('Ground Truth'); axes[1, col].axis('off')

    pred_vis = np.zeros((*pred_mask.shape, 3), dtype=np.float32)
    pred_vis[pred_mask == 0] = [0.2, 0.2, 0.8]
    pred_vis[pred_mask == 1] = [0.2, 0.8, 0.2]
    axes[2, col].imshow(pred_vis); axes[2, col].set_title('Predicted'); axes[2, col].axis('off')

plt.tight_layout()
plt.savefig('unet_segmentation_qualitative.png', dpi=100, bbox_inches='tight')
plt.show()"""))

# Cell 18: Part b header
cells.append(make_cell("markdown", """---
## Part (b): Traditional Pipeline - SIFT + Bag-of-Features + MLP

1. Extract SIFT descriptors from training images
2. Randomly sample M descriptors
3. K-means clustering for visual vocabulary
4. Build BoF histograms for each image
5. Train shallow MLP for 6-class classification
6. Evaluate for K=300, 400, 500; pick best on validation"""))

# Cell 19: SIFT functions
cells.append(make_cell("code", """def load_raw_image_and_mask(base_dataset, global_idx, img_size=256):
    img, (category, seg_mask) = base_dataset[global_idx]
    img = np.array(img); seg_mask = np.array(seg_mask)
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    seg_mask = cv2.resize(seg_mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    return img, seg_mask, category

def extract_sift_descriptors(img, sift, mask=None):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kps, descs = sift.detectAndCompute(gray, None)
    if descs is None:
        return np.array([]).reshape(0, 128), []
    if mask is not None:
        filtered_descs = []
        filtered_kps = []
        for kp, desc in zip(kps, descs):
            x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                if mask[y, x] > 0:
                    filtered_descs.append(desc)
                    filtered_kps.append(kp)
        if len(filtered_descs) == 0:
            return np.array([]).reshape(0, 128), []
        return np.array(filtered_descs, dtype=np.float32), filtered_kps
    return descs.astype(np.float32), kps

print('SIFT extraction functions defined.')"""))

# Cell 20: Extract SIFT
cells.append(make_cell("code", """# Extract SIFT descriptors from all training images
sift = cv2.SIFT_create(nfeatures=500)

print('Extracting SIFT descriptors from training images...')
all_train_descriptors = []
train_labels_bof = []
descs_per_image = []

for i, global_idx in enumerate(train_indices_global):
    img, seg_mask, category = load_raw_image_and_mask(trainval_raw, global_idx)
    descs, _ = extract_sift_descriptors(img, sift)
    all_train_descriptors.append(descs)
    train_labels_bof.append(idx_to_new[category])
    descs_per_image.append(len(descs))
    if (i + 1) % 100 == 0:
        print(f'  Processed {i+1}/{len(train_indices_global)} images')

train_labels_bof = np.array(train_labels_bof)
total_descs = sum(descs_per_image)
print(f'Avg descs/image: {np.mean(descs_per_image):.1f}, Total: {total_descs}')"""))

# Cell 21: Sample descriptors
cells.append(make_cell("code", """# Random sampling of M descriptors for vocabulary construction
M = min(40000, total_descs)
print(f'Sampling M={M} descriptors...')

all_descs_concat = np.vstack([d for d in all_train_descriptors if len(d) > 0])
rng_bof = np.random.RandomState(SEED)
sample_indices_bof = rng_bof.choice(all_descs_concat.shape[0], size=M, replace=False)
sampled_descriptors = all_descs_concat[sample_indices_bof].astype(np.float32)
print(f'Sampled descriptors shape: {sampled_descriptors.shape}')"""))

# Cell 22: BoF functions (FIXED - numpy distance instead of cv2.batchDistance)
cells.append(make_cell("code", """# Build vocabularies and compute histograms
K_VALUES = [300, 400, 500]

def build_vocabulary(descriptors, K, max_iter=100):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, 1.0)
    _, labels, centers = cv2.kmeans(descriptors, K, None, criteria, attempts=3,
                                     flags=cv2.KMEANS_PP_CENTERS)
    return centers

def compute_bof_histogram(descriptors, vocabulary, normalize_l1=True):
    K = vocabulary.shape[0]
    if len(descriptors) == 0:
        return np.zeros(K, dtype=np.float32)
    # Numpy-based squared L2 distance: ||a-b||^2 = ||a||^2 - 2*a.b + ||b||^2
    d = descriptors.astype(np.float32)
    v = vocabulary.astype(np.float32)
    desc_sq = np.sum(d ** 2, axis=1, keepdims=True)
    vocab_sq = np.sum(v ** 2, axis=1, keepdims=True).T
    dist = desc_sq - 2.0 * d @ v.T + vocab_sq
    assignments = np.argmin(dist, axis=1)
    hist = np.bincount(assignments, minlength=K).astype(np.float32)
    if normalize_l1 and hist.sum() > 0:
        hist = hist / hist.sum()
    return hist

def compute_all_histograms(base_dataset, indices, sift, vocabulary,
                           idx_to_new, descriptor_mask=None):
    histograms = []
    labels = []
    for i, global_idx in enumerate(indices):
        img, seg_mask, category = load_raw_image_and_mask(base_dataset, global_idx)
        if descriptor_mask == 'foreground':
            fg_mask = np.zeros(seg_mask.shape, dtype=np.uint8)
            fg_mask[seg_mask == 1] = 255
            fg_mask[seg_mask == 3] = 255
            descs, _ = extract_sift_descriptors(img, sift, mask=fg_mask)
        else:
            descs, _ = extract_sift_descriptors(img, sift)
        hist = compute_bof_histogram(descs, vocabulary)
        histograms.append(hist)
        labels.append(idx_to_new[category])
    return np.array(histograms, dtype=np.float32), np.array(labels)

print('BoF functions defined.')"""))

# Cell 23: Build vocabularies
cells.append(make_cell("code", """# Build vocabularies and histograms for each K
vocabularies = {}
train_hists = {}
val_hists = {}
val_labels_bof_all = None

for K in K_VALUES:
    print(f'\\nBuilding vocabulary with K={K}...')
    vocab = build_vocabulary(sampled_descriptors, K)
    vocabularies[K] = vocab

    t_hists = [compute_bof_histogram(d, vocab) for d in all_train_descriptors]
    train_hists[K] = np.array(t_hists, dtype=np.float32)

    v_hists, v_labels = compute_all_histograms(
        trainval_raw, val_indices_global, sift, vocab, idx_to_new
    )
    val_hists[K] = v_hists
    if val_labels_bof_all is None:
        val_labels_bof_all = v_labels
    print(f'  Train: {train_hists[K].shape}, Val: {val_hists[K].shape}')

print('\\nAll vocabularies and histograms computed.')"""))

# Cell 24: MLP classifier
cells.append(make_cell("code", """class BoFMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_classes=6, dropout_rate=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes))

    def forward(self, x):
        return self.net(x)

def train_mlp(train_X, train_y, val_X, val_y, input_dim, num_classes=6,
              hidden_dim=256, max_epochs=30, patience=5, lr=1e-3,
              weight_decay=1e-4, batch_size=32, dropout_rate=0.3):
    model = BoFMLP(input_dim, hidden_dim, num_classes, dropout_rate).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    train_X_t = torch.from_numpy(train_X).float().to(device)
    train_y_t = torch.from_numpy(train_y).long().to(device)
    val_X_t = torch.from_numpy(val_X).float().to(device)
    val_y_t = torch.from_numpy(val_y).long().to(device)
    best_val_acc = 0.0; best_state = None; patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(train_X_t)); tl = 0.0; tc = 0
        for start in range(0, len(train_X_t), batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            output = model(train_X_t[idx])
            loss = criterion(output, train_y_t[idx])
            loss.backward(); optimizer.step()
            tl += loss.item() * len(idx)
            tc += (output.argmax(1) == train_y_t[idx]).sum().item()
        model.eval()
        with torch.no_grad():
            vo = model(val_X_t)
            vl = criterion(vo, val_y_t).item()
            va = (vo.argmax(1) == val_y_t).float().mean().item()
        history['train_loss'].append(tl/len(train_X_t))
        history['train_acc'].append(tc/len(train_X_t))
        history['val_loss'].append(vl); history['val_acc'].append(va)
        if va > best_val_acc:
            best_val_acc = va; best_state = copy.deepcopy(model.state_dict()); patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'    Early stop epoch {epoch+1}'); break
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f'    Ep {epoch+1:2d} TrAcc:{tc/len(train_X_t):.4f} ValAcc:{va:.4f}')
    model.load_state_dict(best_state)
    return model, best_val_acc, history

print('MLP classifier defined.')"""))

# Cell 25: Train MLPs
cells.append(make_cell("code", """MLP_HIDDEN_DIM = 256; MLP_MAX_EPOCHS = 30; MLP_PATIENCE = 5
MLP_LR = 1e-3; MLP_WEIGHT_DECAY = 1e-4; MLP_DROPOUT = 0.3; MLP_BATCH_SIZE = 32

mlp_results = {}
for K in K_VALUES:
    print(f'\\nTraining MLP with K={K}')
    model, va, hist = train_mlp(train_hists[K], train_labels_bof,
                                 val_hists[K], val_labels_bof_all,
                                 input_dim=K, hidden_dim=MLP_HIDDEN_DIM,
                                 max_epochs=MLP_MAX_EPOCHS, patience=MLP_PATIENCE,
                                 lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY,
                                 batch_size=MLP_BATCH_SIZE, dropout_rate=MLP_DROPOUT)
    mlp_results[K] = {'model': model, 'val_acc': va, 'history': hist}
    print(f'  Best val acc K={K}: {va:.4f}')

best_K = max(mlp_results, key=lambda k: mlp_results[k]['val_acc'])
print(f'\\nBest K: {best_K} val acc: {mlp_results[best_K]["val_acc"]:.4f}')"""))

# Cell 26: Plot MLP curves
cells.append(make_cell("code", """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for K in K_VALUES:
    h = mlp_results[K]['history']
    s = '-' if K == best_K else '--'
    sfx = ' (best)' if K == best_K else ''
    ax1.plot(h['train_loss'], s, label=f'Tr K={K}{sfx}')
    ax1.plot(h['val_loss'], s, label=f'Val K={K}{sfx}')
    ax2.plot(h['train_acc'], s, label=f'Tr K={K}{sfx}')
    ax2.plot(h['val_acc'], s, label=f'Val K={K}{sfx}')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('MLP Loss')
ax1.legend(fontsize=7); ax1.grid(True)
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy'); ax2.set_title('MLP Accuracy')
ax2.legend(fontsize=7); ax2.grid(True)
plt.suptitle(f'BoF+MLP Training Curves (Best K={best_K})', fontsize=13)
plt.tight_layout()
plt.savefig('bof_mlp_training_curves.png', dpi=100, bbox_inches='tight')
plt.show()"""))

# Cell 27: Test BoF
cells.append(make_cell("code", """print(f'Evaluating BoF+MLP (K={best_K}) on TEST set...')

test_hists_bof, test_labels_bof = compute_all_histograms(
    test_raw, test_indices, sift, vocabularies[best_K], idx_to_new
)
best_mlp = mlp_results[best_K]['model']
best_mlp.eval()
with torch.no_grad():
    test_preds_bof = best_mlp(torch.from_numpy(test_hists_bof).float().to(device)).argmax(1).cpu().numpy()

bof_ccr = compute_ccr(test_labels_bof, test_preds_bof)
bof_cm = compute_confusion_matrix(test_labels_bof, test_preds_bof, NUM_CLASSES)

print(f'\\nBoF+MLP CCR (K={best_K}): {bof_ccr:.4f}')
print(f'Confusion Matrix:'); print(bof_cm)

fig = plot_confusion_matrix(bof_cm, CLASS_NAMES, title=f'BoF+MLP (K={best_K}) - Test')
plt.savefig('bof_confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.show()

print(f'\\n--- Comparison ---')
print(f'CNN CCR:     {cnn_ccr:.4f}')
print(f'BoF+MLP CCR: {bof_ccr:.4f}')"""))

# Cell 28: Part c header
cells.append(make_cell("markdown", """---
## Part (c): Background Replacement Verification

Replace backgrounds with low-frequency noise to verify models focus on the pet, not the background."""))

# Cell 29: BG Replace dataset
cells.append(make_cell("code", """class PetDatasetBGReplaced(Dataset):
    def __init__(self, base_dataset, indices, idx_to_new, img_size=256):
        self.base = base_dataset; self.indices = indices
        self.idx_to_new = idx_to_new; self.img_size = img_size
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        img, (category, seg_mask) = self.base[real_idx]
        img = np.array(img); seg_mask = np.array(seg_mask)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        seg_mask = cv2.resize(seg_mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        fg_mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        fg_mask[seg_mask == 1] = 255; fg_mask[seg_mask == 3] = 255
        bg_mask = cv2.bitwise_not(fg_mask)
        noise_bg = np.zeros_like(img, dtype=np.uint8)
        cv2.randu(noise_bg, 0, 256)
        noise_bg = cv2.GaussianBlur(noise_bg, (51, 51), sigmaX=15)
        fg_part = cv2.bitwise_and(img, img, mask=fg_mask)
        bg_part = cv2.bitwise_and(noise_bg, noise_bg, mask=bg_mask)
        composite = cv2.add(fg_part, bg_part)
        new_mask = np.zeros_like(seg_mask, dtype=np.int64)
        new_mask[seg_mask == 1] = 1; new_mask[seg_mask == 2] = 0; new_mask[seg_mask == 3] = 255
        composite = composite.astype(np.float32) / 255.0
        composite = torch.from_numpy(composite).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        composite = (composite - mean) / std
        label = self.idx_to_new[category]
        return composite, torch.tensor(label, dtype=torch.long), torch.from_numpy(new_mask).long()

test_bg_dataset = PetDatasetBGReplaced(test_raw, test_indices, idx_to_new, img_size=IMG_SIZE)
test_bg_loader = DataLoader(test_bg_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f'Background-replaced test dataset: {len(test_bg_dataset)} samples')"""))

# Cell 30: Visualize BG replacement
cells.append(make_cell("code", """fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Background Replacement Examples', fontsize=14)
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
for i in range(4):
    si = i * (len(test_dataset) // 4)
    io, l, _ = test_dataset[si]; ib, _, _ = test_bg_dataset[si]
    axes[0, i].imshow((io * std + mean).clamp(0,1).permute(1,2,0).numpy())
    axes[0, i].set_title(f'Original: {CLASS_NAMES[l.item()]}'); axes[0, i].axis('off')
    axes[1, i].imshow((ib * std + mean).clamp(0,1).permute(1,2,0).numpy())
    axes[1, i].set_title('BG Replaced'); axes[1, i].axis('off')
plt.tight_layout()
plt.savefig('background_replacement_vis.png', dpi=100, bbox_inches='tight')
plt.show()"""))

# Cell 31: CNN on BG replaced
cells.append(make_cell("code", """print('Evaluating CNN on background-replaced test set...')
bg_result = evaluate_unet(unet_model, test_bg_loader, seg_criterion, cls_criterion, best_lambda, device)
bg_cnn_ccr = compute_ccr(bg_result[2], bg_result[3])
bg_cnn_cm = compute_confusion_matrix(bg_result[2], bg_result[3], NUM_CLASSES)
print(f'CNN BG-replaced CCR: {bg_cnn_ccr:.4f} (was {cnn_ccr:.4f})')
fig = plot_confusion_matrix(bg_cnn_cm, CLASS_NAMES, 'CNN on BG-Replaced Test')
plt.savefig('cnn_bg_replaced_cm.png', dpi=100, bbox_inches='tight')
plt.show()"""))

# Cell 32: MLP on BG replaced
cells.append(make_cell("code", """print('Evaluating BoF+MLP on background-replaced test set...')
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
bg_test_hists = []; bg_test_labels = []
for i in range(len(test_bg_dataset)):
    it, label, _ = test_bg_dataset[i]
    img_np = (it * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    img_np = (img_np * 255).astype(np.uint8)
    descs, _ = extract_sift_descriptors(img_np, sift)
    bg_test_hists.append(compute_bof_histogram(descs, vocabularies[best_K]))
    bg_test_labels.append(label.item())
    if (i+1) % 100 == 0: print(f'  {i+1}/{len(test_bg_dataset)}')
bg_test_hists = np.array(bg_test_hists, dtype=np.float32)
bg_test_labels = np.array(bg_test_labels)
best_mlp.eval()
with torch.no_grad():
    bg_mlp_preds = best_mlp(torch.from_numpy(bg_test_hists).float().to(device)).argmax(1).cpu().numpy()
bg_bof_ccr = compute_ccr(bg_test_labels, bg_mlp_preds)
bg_bof_cm = compute_confusion_matrix(bg_test_labels, bg_mlp_preds, NUM_CLASSES)
print(f'BoF+MLP BG-replaced CCR: {bg_bof_ccr:.4f} (was {bof_ccr:.4f})')
fig = plot_confusion_matrix(bg_bof_cm, CLASS_NAMES, f'BoF+MLP (K={best_K}) BG-Replaced')
plt.savefig('bof_bg_replaced_cm.png', dpi=100, bbox_inches='tight')
plt.show()
print(f'\\nBG Impact: CNN drop={cnn_ccr-bg_cnn_ccr:.4f}, MLP drop={bof_ccr-bg_bof_ccr:.4f}')"""))

# Cell 33: Part d header
cells.append(make_cell("markdown", """---
## Part (d): Foreground-Guided Visual Vocabulary (Optional)

Build vocabulary using only foreground SIFT descriptors.
Two variants for histogram construction:
1. Use all SIFT descriptors for all images
2. Use foreground-only SIFT for training, all SIFT for test"""))

# Cell 34: FG SIFT extraction
cells.append(make_cell("code", """print('Extracting foreground-only SIFT descriptors from training images...')
fg_train_descriptors = []
for i, gi in enumerate(train_indices_global):
    img, seg_mask, _ = load_raw_image_and_mask(trainval_raw, gi)
    fg_m = np.zeros(seg_mask.shape, dtype=np.uint8)
    fg_m[seg_mask == 1] = 255; fg_m[seg_mask == 3] = 255
    descs, _ = extract_sift_descriptors(img, sift, mask=fg_m)
    fg_train_descriptors.append(descs)
    if (i+1) % 100 == 0: print(f'  {i+1}/{len(train_indices_global)}')

total_fg = sum(len(d) for d in fg_train_descriptors)
M_fg = min(40000, total_fg)
fg_concat = np.vstack([d for d in fg_train_descriptors if len(d) > 0])
rng_fg = np.random.RandomState(SEED)
fg_sampled = fg_concat[rng_fg.choice(fg_concat.shape[0], size=M_fg, replace=False)].astype(np.float32)
print(f'Sampled {M_fg} foreground descriptors.')"""))

# Cell 35: FG vocabulary + histograms
cells.append(make_cell("code", """K_fg = best_K
print(f'Building FG vocabulary K={K_fg}...')
fg_vocab = build_vocabulary(fg_sampled, K_fg)

print('Variant 1: All SIFT for all histograms...')
fg_v1_train = np.array([compute_bof_histogram(d, fg_vocab) for d in all_train_descriptors], dtype=np.float32)
fg_v1_val_hists, fg_v1_val_labels = compute_all_histograms(trainval_raw, val_indices_global, sift, fg_vocab, idx_to_new)
fg_v1_test_hists, fg_v1_test_labels = compute_all_histograms(test_raw, test_indices, sift, fg_vocab, idx_to_new)

print('Variant 2: FG SIFT for train...')
fg_v2_train = np.array([compute_bof_histogram(d, fg_vocab) for d in fg_train_descriptors], dtype=np.float32)
print(f'V1 Train: {fg_v1_train.shape}, V2 Train: {fg_v2_train.shape}')"""))

# Cell 36: Train FG MLPs
cells.append(make_cell("code", """print('Training Variant 1 MLP...')
fg_mlp_v1, fg_v1_va, _ = train_mlp(fg_v1_train, train_labels_bof, fg_v1_val_hists, fg_v1_val_labels,
                                     input_dim=K_fg, hidden_dim=MLP_HIDDEN_DIM, max_epochs=MLP_MAX_EPOCHS,
                                     patience=MLP_PATIENCE, lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY,
                                     batch_size=MLP_BATCH_SIZE, dropout_rate=MLP_DROPOUT)
print(f'V1 Val Acc: {fg_v1_va:.4f}')

print('Training Variant 2 MLP...')
fg_mlp_v2, fg_v2_va, _ = train_mlp(fg_v2_train, train_labels_bof, fg_v1_val_hists, fg_v1_val_labels,
                                     input_dim=K_fg, hidden_dim=MLP_HIDDEN_DIM, max_epochs=MLP_MAX_EPOCHS,
                                     patience=MLP_PATIENCE, lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY,
                                     batch_size=MLP_BATCH_SIZE, dropout_rate=MLP_DROPOUT)
print(f'V2 Val Acc: {fg_v2_va:.4f}')"""))

# Cell 37: Test FG variants
cells.append(make_cell("code", """fg_mlp_v1.eval(); fg_mlp_v2.eval()
with torch.no_grad():
    v1_preds = fg_mlp_v1(torch.from_numpy(fg_v1_test_hists).float().to(device)).argmax(1).cpu().numpy()
    v2_preds = fg_mlp_v2(torch.from_numpy(fg_v1_test_hists).float().to(device)).argmax(1).cpu().numpy()
fg_v1_ccr = compute_ccr(fg_v1_test_labels, v1_preds)
fg_v2_ccr = compute_ccr(fg_v1_test_labels, v2_preds)
fg_v1_cm = compute_confusion_matrix(fg_v1_test_labels, v1_preds, NUM_CLASSES)
fg_v2_cm = compute_confusion_matrix(fg_v1_test_labels, v2_preds, NUM_CLASSES)
print(f'FG Vocab V1 CCR: {fg_v1_ccr:.4f}')
print(f'FG Vocab V2 CCR: {fg_v2_ccr:.4f}')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
short = [n[:8] for n in CLASS_NAMES]
for ax, cm, title in [(ax1, fg_v1_cm, f'V1 CCR={fg_v1_ccr:.4f}'), (ax2, fg_v2_cm, f'V2 CCR={fg_v2_ccr:.4f}')]:
    im = ax.imshow(cm, cmap=plt.cm.Blues); ax.set_title(title); plt.colorbar(im, ax=ax)
    ax.set_xticks(range(6)); ax.set_xticklabels(short, rotation=45, ha='right')
    ax.set_yticks(range(6)); ax.set_yticklabels(short)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    color='white' if cm[i,j] > cm.max()/2 else 'black')
plt.suptitle('FG-Guided Vocabulary', fontsize=13)
plt.tight_layout()
plt.savefig('fg_vocab_confusion_matrices.png', dpi=100, bbox_inches='tight')
plt.show()"""))

# Cell 38: Results header
cells.append(make_cell("markdown", "---\n## RESULTS SUMMARY"))

# Cell 39: Results summary
cells.append(make_cell("code", """print('=' * 70)
print('                      RESULTS SUMMARY')
print('=' * 70)

print('\\n--- Part (a): U-Net CNN ---')
print(f'  Best lambda: {best_lambda}')
print(f'  LR={LEARNING_RATE}, WD={WEIGHT_DECAY}, Dropout={DROPOUT_RATE}, BS={BATCH_SIZE}, Patience={PATIENCE}')
print(f'  Classification CCR: {cnn_ccr:.4f}')
print(f'  Segmentation mIoU: {cnn_miou:.4f} (BG:{cnn_iou_per_class[0]:.4f}, FG:{cnn_iou_per_class[1]:.4f})')

print('\\n--- Part (b): BoF + MLP ---')
print(f'  Best K: {best_K}, M={M}')
for K in K_VALUES:
    print(f'  K={K} Val Acc: {mlp_results[K]["val_acc"]:.4f}')
print(f'  Test CCR (K={best_K}): {bof_ccr:.4f}')

print('\\n--- Part (c): BG Replacement ---')
print(f'  CNN: Orig={cnn_ccr:.4f} BG-Rep={bg_cnn_ccr:.4f} Drop={cnn_ccr-bg_cnn_ccr:.4f}')
print(f'  MLP: Orig={bof_ccr:.4f} BG-Rep={bg_bof_ccr:.4f} Drop={bof_ccr-bg_bof_ccr:.4f}')

print('\\n--- Part (d): FG-Guided Vocabulary ---')
print(f'  V1 (All SIFT, FG vocab) CCR: {fg_v1_ccr:.4f}')
print(f'  V2 (FG train, FG vocab) CCR: {fg_v2_ccr:.4f}')
print(f'  Standard BoF CCR: {bof_ccr:.4f}')

print('\\n' + '=' * 70)

# Final segmentation examples
unet_model.eval()
fig, axes = plt.subplots(3, 3, figsize=(12, 12))
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
for col in range(3):
    si = col * (len(test_dataset) // 3)
    img, label, mask = test_dataset[si]
    with torch.no_grad():
        co, so = unet_model(img.unsqueeze(0).to(device))
    pm = so.argmax(1).squeeze().cpu().numpy(); pc = co.argmax(1).item()
    id_ = (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    mn = mask.numpy()
    axes[0, col].imshow(id_); axes[0, col].set_title(f'T:{CLASS_NAMES[label.item()]}\\nP:{CLASS_NAMES[pc]}'); axes[0, col].axis('off')
    gt = np.zeros((*mn.shape, 3), dtype=np.float32)
    gt[mn==0]=[0.2,0.2,0.8]; gt[mn==1]=[0.2,0.8,0.2]; gt[mn==255]=[0.8,0.2,0.2]
    axes[1, col].imshow(gt); axes[1, col].set_title('GT'); axes[1, col].axis('off')
    pv = np.zeros((*pm.shape, 3), dtype=np.float32)
    pv[pm==0]=[0.2,0.2,0.8]; pv[pm==1]=[0.2,0.8,0.2]
    axes[2, col].imshow(pv); axes[2, col].set_title('Pred'); axes[2, col].axis('off')
plt.suptitle('Final Segmentation Examples', fontsize=14)
plt.tight_layout()
plt.savefig('final_segmentation_examples.png', dpi=100, bbox_inches='tight')
plt.show()

print('\\nAll results and figures saved.')
print('PIPELINE COMPLETE.')"""))

# Build notebook
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.11"
        }
    },
    "cells": cells
}

with open('PetClassification_CV_2025.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f'Notebook written with {len(cells)} cells.')
