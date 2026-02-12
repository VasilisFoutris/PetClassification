"""
Complete Pet Classification Pipeline Runner
Runs all 4 parts: U-Net, BoF+MLP, Background Verification, FG Vocabulary
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
import copy
import time

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')
sys.stdout.flush()

# ============================================================
# 1. DATA LOADING
# ============================================================
print('\n' + '='*60)
print('STEP 1: Loading and preparing data...')
print('='*60)
sys.stdout.flush()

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

TARGET_BREEDS = ['Abyssinian', 'Bengal', 'Birman', 'Boxer',
                 'English Cocker Spaniel', 'German Shorthaired']
class_to_idx = trainval_raw.class_to_idx
target_class_indices = {b: class_to_idx[b] for b in TARGET_BREEDS}
target_idx_set = set(target_class_indices.values())
sorted_target_indices = sorted(target_class_indices.values())
idx_to_new = {old: new for new, old in enumerate(sorted_target_indices)}
new_to_name = {}
for i, orig_idx in enumerate(sorted_target_indices):
    for breed, bidx in target_class_indices.items():
        if bidx == orig_idx:
            new_to_name[i] = breed
            break
CLASS_NAMES = [new_to_name[i] for i in range(6)]
NUM_CLASSES = 6

def filter_indices(dataset, target_idx_set):
    return [i for i in range(len(dataset)) if dataset._labels[i] in target_idx_set]

trainval_indices = filter_indices(trainval_raw, target_idx_set)
test_indices = filter_indices(test_raw, target_idx_set)

rng = np.random.RandomState(SEED)
shuffled_trainval = np.array(trainval_indices)
rng.shuffle(shuffled_trainval)
split_point = int(0.8 * len(shuffled_trainval))
train_indices_global = shuffled_trainval[:split_point].tolist()
val_indices_global = shuffled_trainval[split_point:].tolist()

print(f'Train: {len(train_indices_global)}, Val: {len(val_indices_global)}, Test: {len(test_indices)}')
assert len(set(train_indices_global) & set(val_indices_global)) == 0

IMG_SIZE = 256
BATCH_SIZE = 16

class PetDataset(Dataset):
    def __init__(self, base_dataset, indices, idx_to_new, img_size=256, augment=False):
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
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        seg_mask = cv2.resize(seg_mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        new_mask = np.zeros_like(seg_mask, dtype=np.int64)
        new_mask[seg_mask == 1] = 1
        new_mask[seg_mask == 2] = 0
        new_mask[seg_mask == 3] = 255
        label = self.idx_to_new[category]
        if self.augment and np.random.rand() > 0.5:
            img = np.fliplr(img).copy()
            new_mask = np.fliplr(new_mask).copy()
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = (img - mean) / std
        return img, torch.tensor(label, dtype=torch.long), torch.from_numpy(new_mask).long()

train_dataset = PetDataset(trainval_raw, train_indices_global, idx_to_new, IMG_SIZE, augment=True)
val_dataset = PetDataset(trainval_raw, val_indices_global, idx_to_new, IMG_SIZE, augment=False)
test_dataset = PetDataset(test_raw, test_indices, idx_to_new, IMG_SIZE, augment=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

print('Data loading complete.')
sys.stdout.flush()

# ============================================================
# EVALUATION METRICS
# ============================================================
def compute_confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def compute_ccr(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true) if len(y_true) > 0 else 0.0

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
    ax.set_xticks(tick_marks); ax.set_xticklabels(short_names, rotation=45, ha='right')
    ax.set_yticks(tick_marks); ax.set_yticklabels(short_names)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')
    ax.set_ylabel('True Label'); ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    return fig

# ============================================================
# 2. PART (a): U-Net CNN
# ============================================================
print('\n' + '='*60)
print('STEP 2: Part (a) - Training U-Net CNN...')
print('='*60)
sys.stdout.flush()

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_rate=0.0):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                  nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
        if dropout_rate > 0: layers.append(nn.Dropout2d(dropout_rate))
        self.block = nn.Sequential(*layers)
    def forward(self, x): return self.block(x)

class DualHeadUNet(nn.Module):
    def __init__(self, in_channels=3, num_seg_classes=2, num_cls_classes=6, base_filters=32, dropout_rate=0.2):
        super().__init__()
        f = base_filters
        self.enc1 = ConvBlock(in_channels, f, dropout_rate); self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(f, f*2, dropout_rate); self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(f*2, f*4, dropout_rate); self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(f*4, f*8, dropout_rate)
        self.cls_pool = nn.AdaptiveAvgPool2d(1); self.cls_fc = nn.Linear(f*8, num_cls_classes)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec3 = ConvBlock(f*8 + f*4, f*4, dropout_rate)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2 = ConvBlock(f*4 + f*2, f*2, dropout_rate)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1 = ConvBlock(f*2 + f, f, dropout_rate)
        self.seg_head = nn.Conv2d(f, num_seg_classes, 1)
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool1(e1)); e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        cls_feat = self.cls_pool(b).view(b.size(0), -1)
        cls_out = self.cls_fc(cls_feat)
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        seg_out = self.seg_head(d1)
        return cls_out, seg_out

def train_unet_one_epoch(model, loader, optimizer, seg_criterion, cls_criterion, lam, device):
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
        all_cls_true.append(labels.cpu().numpy()); all_cls_pred.append(cls_preds.cpu().numpy())
        all_seg_true.append(masks.cpu().numpy()); all_seg_pred.append(seg_out.argmax(1).cpu().numpy())
    return (total_loss / total_samples, total_cls_correct / total_samples,
            np.concatenate(all_cls_true), np.concatenate(all_cls_pred),
            np.concatenate(all_seg_true), np.concatenate(all_seg_pred))

# Training
LAMBDA_VALUES = [0.5, 1.0, 2.0]
MAX_EPOCHS = 30
PATIENCE = 5
WEIGHT_DECAY = 1e-4
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.2

best_val_acc = 0.0; best_lambda = None; best_model_state = None
all_training_histories = {}

for lam in LAMBDA_VALUES:
    print(f'\nTraining U-Net with lambda={lam}')
    sys.stdout.flush()
    model = DualHeadUNet(base_filters=32, dropout_rate=DROPOUT_RATE).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    seg_criterion = nn.CrossEntropyLoss(ignore_index=255)
    cls_criterion = nn.CrossEntropyLoss()
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_epoch_val_acc = 0.0; best_epoch_state = None; patience_counter = 0

    for epoch in range(MAX_EPOCHS):
        t0 = time.time()
        train_loss, train_acc = train_unet_one_epoch(model, train_loader, optimizer, seg_criterion, cls_criterion, lam, device)
        val_result = evaluate_unet(model, val_loader, seg_criterion, cls_criterion, lam, device)
        val_loss, val_acc = val_result[0], val_result[1]
        scheduler.step(val_loss)
        history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss); history['val_acc'].append(val_acc)
        elapsed = time.time() - t0
        print(f'  Epoch {epoch+1:2d}/{MAX_EPOCHS} | TrLoss:{train_loss:.4f} TrAcc:{train_acc:.4f} | ValLoss:{val_loss:.4f} ValAcc:{val_acc:.4f} | {elapsed:.0f}s')
        sys.stdout.flush()
        if val_acc > best_epoch_val_acc:
            best_epoch_val_acc = val_acc
            best_epoch_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f'  Early stopping at epoch {epoch+1}')
                break
    all_training_histories[lam] = history
    if best_epoch_val_acc > best_val_acc:
        best_val_acc = best_epoch_val_acc; best_lambda = lam; best_model_state = best_epoch_state
    print(f'  Best val acc for lambda={lam}: {best_epoch_val_acc:.4f}')
    sys.stdout.flush()

print(f'\nBest lambda: {best_lambda} with val acc: {best_val_acc:.4f}')

# Plot training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for lam, hist in all_training_histories.items():
    m = 'o-' if lam == best_lambda else '--'
    s = ' (best)' if lam == best_lambda else ''
    ax1.plot(hist['train_loss'], m, label=f'Tr lam={lam}{s}', markersize=3)
    ax1.plot(hist['val_loss'], m, label=f'Val lam={lam}{s}', markersize=3)
    ax2.plot(hist['train_acc'], m, label=f'Tr lam={lam}{s}', markersize=3)
    ax2.plot(hist['val_acc'], m, label=f'Val lam={lam}{s}', markersize=3)
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('Loss'); ax1.legend(fontsize=7); ax1.grid(True)
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy'); ax2.set_title('Accuracy'); ax2.legend(fontsize=7); ax2.grid(True)
plt.suptitle(f'U-Net Training (Best lam={best_lambda})', fontsize=13)
plt.tight_layout(); plt.savefig('unet_training_curves.png', dpi=100, bbox_inches='tight'); plt.close()

# Test evaluation
print('\nEvaluating U-Net on test set...')
sys.stdout.flush()
unet_model = DualHeadUNet(base_filters=32, dropout_rate=DROPOUT_RATE).to(device)
unet_model.load_state_dict(best_model_state)
seg_criterion = nn.CrossEntropyLoss(ignore_index=255)
cls_criterion = nn.CrossEntropyLoss()
test_result = evaluate_unet(unet_model, test_loader, seg_criterion, cls_criterion, best_lambda, device)
_, _, cls_true, cls_pred, seg_true, seg_pred = test_result

cnn_ccr = compute_ccr(cls_true, cls_pred)
cnn_cm = compute_confusion_matrix(cls_true, cls_pred, NUM_CLASSES)
cnn_miou, cnn_iou_per_class = compute_miou(seg_pred, seg_true, 2, 255)

print(f'CNN CCR: {cnn_ccr:.4f}')
print(f'CNN mIoU: {cnn_miou:.4f} (BG: {cnn_iou_per_class[0]:.4f}, FG: {cnn_iou_per_class[1]:.4f})')
print(f'Confusion Matrix:\n{cnn_cm}')

fig = plot_confusion_matrix(cnn_cm, CLASS_NAMES, 'U-Net Classification - Test')
plt.savefig('unet_confusion_matrix.png', dpi=100, bbox_inches='tight'); plt.close()

# Qualitative segmentation
unet_model.eval()
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
mean_t = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std_t = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
for col, si in enumerate([0, len(test_dataset)//6, len(test_dataset)//3, len(test_dataset)//2]):
    img, label, mask = test_dataset[si]
    with torch.no_grad():
        co, so = unet_model(img.unsqueeze(0).to(device))
    pm = so.argmax(1).squeeze().cpu().numpy(); pc = co.argmax(1).item()
    id_ = (img * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy()
    mn = mask.numpy()
    axes[0, col].imshow(id_); axes[0, col].set_title(f'T:{CLASS_NAMES[label.item()][:10]}\nP:{CLASS_NAMES[pc][:10]}'); axes[0, col].axis('off')
    gt = np.zeros((*mn.shape, 3), dtype=np.float32)
    gt[mn==0]=[0.2,0.2,0.8]; gt[mn==1]=[0.2,0.8,0.2]; gt[mn==255]=[0.8,0.2,0.2]
    axes[1, col].imshow(gt); axes[1, col].set_title('GT Mask'); axes[1, col].axis('off')
    pv = np.zeros((*pm.shape, 3), dtype=np.float32)
    pv[pm==0]=[0.2,0.2,0.8]; pv[pm==1]=[0.2,0.8,0.2]
    axes[2, col].imshow(pv); axes[2, col].set_title('Pred Mask'); axes[2, col].axis('off')
plt.suptitle('U-Net Segmentation Results', fontsize=14)
plt.tight_layout(); plt.savefig('unet_segmentation_qualitative.png', dpi=100, bbox_inches='tight'); plt.close()
print('Part (a) complete.')
sys.stdout.flush()

# Save model state
torch.save(best_model_state, 'unet_best_model.pth')

# ============================================================
# 3. PART (b): SIFT + BoF + MLP
# ============================================================
print('\n' + '='*60)
print('STEP 3: Part (b) - SIFT + BoF + MLP Pipeline...')
print('='*60)
sys.stdout.flush()

def load_raw_image_and_mask(base_dataset, global_idx, img_size=256):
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
        filtered = []
        for kp, desc in zip(kps, descs):
            x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                if mask[y, x] > 0:
                    filtered.append(desc)
        if len(filtered) == 0:
            return np.array([]).reshape(0, 128), []
        return np.array(filtered, dtype=np.float32), []
    return descs.astype(np.float32), kps

def compute_bof_histogram(descriptors, vocabulary, normalize_l1=True):
    K = vocabulary.shape[0]
    if len(descriptors) == 0:
        return np.zeros(K, dtype=np.float32)
    d = descriptors.astype(np.float32); v = vocabulary.astype(np.float32)
    desc_sq = np.sum(d**2, axis=1, keepdims=True)
    vocab_sq = np.sum(v**2, axis=1, keepdims=True).T
    dist = desc_sq - 2.0 * d @ v.T + vocab_sq
    assignments = np.argmin(dist, axis=1)
    hist = np.bincount(assignments, minlength=K).astype(np.float32)
    if normalize_l1 and hist.sum() > 0:
        hist = hist / hist.sum()
    return hist

def build_vocabulary(descriptors, K, max_iter=100):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, 1.0)
    _, labels, centers = cv2.kmeans(descriptors, K, None, criteria, attempts=3, flags=cv2.KMEANS_PP_CENTERS)
    return centers

# Extract SIFT
sift = cv2.SIFT_create(nfeatures=500)
print('Extracting SIFT descriptors from training images...')
all_train_descriptors = []; train_labels_bof = []; descs_per_image = []
for i, global_idx in enumerate(train_indices_global):
    img, seg_mask, category = load_raw_image_and_mask(trainval_raw, global_idx)
    descs, _ = extract_sift_descriptors(img, sift)
    all_train_descriptors.append(descs)
    train_labels_bof.append(idx_to_new[category])
    descs_per_image.append(len(descs))
    if (i + 1) % 100 == 0:
        print(f'  {i+1}/{len(train_indices_global)}')
        sys.stdout.flush()
train_labels_bof = np.array(train_labels_bof)
total_descs = sum(descs_per_image)
print(f'Avg descs/image: {np.mean(descs_per_image):.1f}, Total: {total_descs}, Zero: {sum(1 for d in descs_per_image if d==0)}')

M = min(40000, total_descs)
all_descs_concat = np.vstack([d for d in all_train_descriptors if len(d) > 0])
rng_bof = np.random.RandomState(SEED)
sample_idx = rng_bof.choice(all_descs_concat.shape[0], size=M, replace=False)
sampled_descriptors = all_descs_concat[sample_idx].astype(np.float32)
print(f'Sampled M={M} descriptors')
sys.stdout.flush()

# Build vocabularies and histograms
K_VALUES = [300, 400, 500]
vocabularies = {}; train_hists = {}; val_hists = {}; val_labels_bof_all = None

for K in K_VALUES:
    print(f'\nBuilding vocabulary K={K}...')
    sys.stdout.flush()
    vocab = build_vocabulary(sampled_descriptors, K)
    vocabularies[K] = vocab

    t_hists = [compute_bof_histogram(d, vocab) for d in all_train_descriptors]
    train_hists[K] = np.array(t_hists, dtype=np.float32)

    v_hists = []; v_labels = []
    for gi in val_indices_global:
        img, _, cat = load_raw_image_and_mask(trainval_raw, gi)
        descs, _ = extract_sift_descriptors(img, sift)
        v_hists.append(compute_bof_histogram(descs, vocab))
        v_labels.append(idx_to_new[cat])
    val_hists[K] = np.array(v_hists, dtype=np.float32)
    if val_labels_bof_all is None:
        val_labels_bof_all = np.array(v_labels)
    print(f'  Train hists: {train_hists[K].shape}, Val hists: {val_hists[K].shape}')
    sys.stdout.flush()

# MLP
class BoFMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_classes=6, dropout_rate=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes))
    def forward(self, x): return self.net(x)

def train_mlp(train_X, train_y, val_X, val_y, input_dim, num_classes=6, hidden_dim=256,
              max_epochs=30, patience=5, lr=1e-3, weight_decay=1e-4, batch_size=32, dropout_rate=0.3):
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
            tl += loss.item() * len(idx); tc += (output.argmax(1) == train_y_t[idx]).sum().item()
        model.eval()
        with torch.no_grad():
            vo = model(val_X_t)
            vl = criterion(vo, val_y_t).item()
            va = (vo.argmax(1) == val_y_t).float().mean().item()
        history['train_loss'].append(tl/len(train_X_t)); history['train_acc'].append(tc/len(train_X_t))
        history['val_loss'].append(vl); history['val_acc'].append(va)
        if va > best_val_acc:
            best_val_acc = va; best_state = copy.deepcopy(model.state_dict()); patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'    Early stop epoch {epoch+1}'); break
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f'    Ep {epoch+1:2d} TrAcc:{tc/len(train_X_t):.4f} ValAcc:{va:.4f}')
            sys.stdout.flush()
    model.load_state_dict(best_state)
    return model, best_val_acc, history

MLP_HIDDEN_DIM = 256; MLP_MAX_EPOCHS = 30; MLP_PATIENCE = 5
MLP_LR = 1e-3; MLP_WEIGHT_DECAY = 1e-4; MLP_DROPOUT = 0.3; MLP_BATCH_SIZE = 32

mlp_results = {}
for K in K_VALUES:
    print(f'\nTraining MLP K={K}')
    sys.stdout.flush()
    model, va, hist = train_mlp(train_hists[K], train_labels_bof, val_hists[K], val_labels_bof_all,
                                 input_dim=K, hidden_dim=MLP_HIDDEN_DIM, max_epochs=MLP_MAX_EPOCHS,
                                 patience=MLP_PATIENCE, lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY,
                                 batch_size=MLP_BATCH_SIZE, dropout_rate=MLP_DROPOUT)
    mlp_results[K] = {'model': model, 'val_acc': va, 'history': hist}
    print(f'  Best val acc K={K}: {va:.4f}')

best_K = max(mlp_results, key=lambda k: mlp_results[k]['val_acc'])
print(f'\nBest K: {best_K} val acc: {mlp_results[best_K]["val_acc"]:.4f}')

# Plot MLP curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for K in K_VALUES:
    h = mlp_results[K]['history']; s = '-' if K == best_K else '--'; sfx = ' (best)' if K == best_K else ''
    ax1.plot(h['train_loss'], s, label=f'Tr K={K}{sfx}'); ax1.plot(h['val_loss'], s, label=f'Val K={K}{sfx}')
    ax2.plot(h['train_acc'], s, label=f'Tr K={K}{sfx}'); ax2.plot(h['val_acc'], s, label=f'Val K={K}{sfx}')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('MLP Loss'); ax1.legend(fontsize=7); ax1.grid(True)
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy'); ax2.set_title('MLP Accuracy'); ax2.legend(fontsize=7); ax2.grid(True)
plt.suptitle(f'BoF+MLP (Best K={best_K})', fontsize=13)
plt.tight_layout(); plt.savefig('bof_mlp_training_curves.png', dpi=100, bbox_inches='tight'); plt.close()

# Test
print('Computing test histograms...')
sys.stdout.flush()
test_hists_bof = []; test_labels_bof = []
for gi in test_indices:
    img, _, cat = load_raw_image_and_mask(test_raw, gi)
    descs, _ = extract_sift_descriptors(img, sift)
    test_hists_bof.append(compute_bof_histogram(descs, vocabularies[best_K]))
    test_labels_bof.append(idx_to_new[cat])
test_hists_bof = np.array(test_hists_bof, dtype=np.float32)
test_labels_bof = np.array(test_labels_bof)

best_mlp = mlp_results[best_K]['model']; best_mlp.eval()
with torch.no_grad():
    test_preds_bof = best_mlp(torch.from_numpy(test_hists_bof).float().to(device)).argmax(1).cpu().numpy()
bof_ccr = compute_ccr(test_labels_bof, test_preds_bof)
bof_cm = compute_confusion_matrix(test_labels_bof, test_preds_bof, NUM_CLASSES)
print(f'BoF+MLP CCR (K={best_K}): {bof_ccr:.4f}')
print(f'Confusion Matrix:\n{bof_cm}')
fig = plot_confusion_matrix(bof_cm, CLASS_NAMES, f'BoF+MLP (K={best_K}) - Test')
plt.savefig('bof_confusion_matrix.png', dpi=100, bbox_inches='tight'); plt.close()
print('Part (b) complete.')
sys.stdout.flush()

# ============================================================
# 4. PART (c): Background Replacement
# ============================================================
print('\n' + '='*60)
print('STEP 4: Part (c) - Background Replacement Verification...')
print('='*60)
sys.stdout.flush()

class PetDatasetBGReplaced(Dataset):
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

test_bg_dataset = PetDatasetBGReplaced(test_raw, test_indices, idx_to_new, IMG_SIZE)
test_bg_loader = DataLoader(test_bg_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Visualize
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
mean_t = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std_t = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
for i in range(4):
    si = i * (len(test_dataset) // 4)
    io, l, _ = test_dataset[si]; ib, _, _ = test_bg_dataset[si]
    axes[0, i].imshow((io * std_t + mean_t).clamp(0,1).permute(1,2,0).numpy())
    axes[0, i].set_title(f'Orig: {CLASS_NAMES[l.item()][:10]}'); axes[0, i].axis('off')
    axes[1, i].imshow((ib * std_t + mean_t).clamp(0,1).permute(1,2,0).numpy())
    axes[1, i].set_title('BG Replaced'); axes[1, i].axis('off')
plt.suptitle('Background Replacement', fontsize=14)
plt.tight_layout(); plt.savefig('background_replacement_vis.png', dpi=100, bbox_inches='tight'); plt.close()

# CNN on BG-replaced
print('Evaluating CNN on BG-replaced test set...')
sys.stdout.flush()
bg_result = evaluate_unet(unet_model, test_bg_loader, seg_criterion, cls_criterion, best_lambda, device)
bg_cnn_ccr = compute_ccr(bg_result[2], bg_result[3])
bg_cnn_cm = compute_confusion_matrix(bg_result[2], bg_result[3], NUM_CLASSES)
print(f'CNN BG-replaced CCR: {bg_cnn_ccr:.4f} (was {cnn_ccr:.4f})')
fig = plot_confusion_matrix(bg_cnn_cm, CLASS_NAMES, 'CNN on BG-Replaced Test')
plt.savefig('cnn_bg_replaced_cm.png', dpi=100, bbox_inches='tight'); plt.close()

# MLP on BG-replaced
print('Evaluating BoF+MLP on BG-replaced test set...')
sys.stdout.flush()
bg_test_hists = []; bg_test_labels = []
for i in range(len(test_bg_dataset)):
    it, label, _ = test_bg_dataset[i]
    img_np = (it * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy()
    img_np = (img_np * 255).astype(np.uint8)
    descs, _ = extract_sift_descriptors(img_np, sift)
    bg_test_hists.append(compute_bof_histogram(descs, vocabularies[best_K]))
    bg_test_labels.append(label.item())
    if (i+1) % 100 == 0:
        print(f'  {i+1}/{len(test_bg_dataset)}')
        sys.stdout.flush()
bg_test_hists = np.array(bg_test_hists, dtype=np.float32)
bg_test_labels = np.array(bg_test_labels)
best_mlp.eval()
with torch.no_grad():
    bg_mlp_preds = best_mlp(torch.from_numpy(bg_test_hists).float().to(device)).argmax(1).cpu().numpy()
bg_bof_ccr = compute_ccr(bg_test_labels, bg_mlp_preds)
bg_bof_cm = compute_confusion_matrix(bg_test_labels, bg_mlp_preds, NUM_CLASSES)
print(f'BoF+MLP BG-replaced CCR: {bg_bof_ccr:.4f} (was {bof_ccr:.4f})')
fig = plot_confusion_matrix(bg_bof_cm, CLASS_NAMES, f'BoF+MLP (K={best_K}) BG-Replaced')
plt.savefig('bof_bg_replaced_cm.png', dpi=100, bbox_inches='tight'); plt.close()
print(f'\nBG Impact: CNN drop={cnn_ccr-bg_cnn_ccr:.4f}, MLP drop={bof_ccr-bg_bof_ccr:.4f}')
print('Part (c) complete.')
sys.stdout.flush()

# ============================================================
# 5. PART (d): Foreground-Guided Vocabulary
# ============================================================
print('\n' + '='*60)
print('STEP 5: Part (d) - Foreground-Guided Vocabulary...')
print('='*60)
sys.stdout.flush()

# Extract FG-only SIFT
print('Extracting foreground-only SIFT...')
fg_train_descriptors = []
for i, gi in enumerate(train_indices_global):
    img, seg_mask, _ = load_raw_image_and_mask(trainval_raw, gi)
    fg_m = np.zeros(seg_mask.shape, dtype=np.uint8)
    fg_m[seg_mask == 1] = 255; fg_m[seg_mask == 3] = 255
    descs, _ = extract_sift_descriptors(img, sift, mask=fg_m)
    fg_train_descriptors.append(descs)
    if (i+1) % 100 == 0:
        print(f'  {i+1}/{len(train_indices_global)}')
        sys.stdout.flush()

total_fg = sum(len(d) for d in fg_train_descriptors)
M_fg = min(40000, total_fg)
fg_concat = np.vstack([d for d in fg_train_descriptors if len(d) > 0])
rng_fg = np.random.RandomState(SEED)
fg_sampled = fg_concat[rng_fg.choice(fg_concat.shape[0], size=M_fg, replace=False)].astype(np.float32)

K_fg = best_K
print(f'Building FG vocabulary K={K_fg}...')
sys.stdout.flush()
fg_vocab = build_vocabulary(fg_sampled, K_fg)

# Variant 1: All SIFT for all histograms
print('Variant 1: All SIFT for all histograms...')
fg_v1_train = np.array([compute_bof_histogram(d, fg_vocab) for d in all_train_descriptors], dtype=np.float32)
fg_v1_val = []; fg_v1_val_labels = []
for gi in val_indices_global:
    img, _, cat = load_raw_image_and_mask(trainval_raw, gi)
    descs, _ = extract_sift_descriptors(img, sift)
    fg_v1_val.append(compute_bof_histogram(descs, fg_vocab))
    fg_v1_val_labels.append(idx_to_new[cat])
fg_v1_val = np.array(fg_v1_val, dtype=np.float32)
fg_v1_val_labels = np.array(fg_v1_val_labels)
fg_v1_test = []; fg_v1_test_labels = []
for gi in test_indices:
    img, _, cat = load_raw_image_and_mask(test_raw, gi)
    descs, _ = extract_sift_descriptors(img, sift)
    fg_v1_test.append(compute_bof_histogram(descs, fg_vocab))
    fg_v1_test_labels.append(idx_to_new[cat])
fg_v1_test = np.array(fg_v1_test, dtype=np.float32)
fg_v1_test_labels = np.array(fg_v1_test_labels)

# Variant 2: FG SIFT for train, all SIFT for test
print('Variant 2: FG SIFT for train...')
fg_v2_train = np.array([compute_bof_histogram(d, fg_vocab) for d in fg_train_descriptors], dtype=np.float32)

# Train MLPs
print('\nTraining Variant 1 MLP...')
sys.stdout.flush()
fg_mlp_v1, fg_v1_va, _ = train_mlp(fg_v1_train, train_labels_bof, fg_v1_val, fg_v1_val_labels,
                                     input_dim=K_fg, hidden_dim=MLP_HIDDEN_DIM, max_epochs=MLP_MAX_EPOCHS,
                                     patience=MLP_PATIENCE, lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY,
                                     batch_size=MLP_BATCH_SIZE, dropout_rate=MLP_DROPOUT)
print(f'V1 Val Acc: {fg_v1_va:.4f}')

print('Training Variant 2 MLP...')
sys.stdout.flush()
fg_mlp_v2, fg_v2_va, _ = train_mlp(fg_v2_train, train_labels_bof, fg_v1_val, fg_v1_val_labels,
                                     input_dim=K_fg, hidden_dim=MLP_HIDDEN_DIM, max_epochs=MLP_MAX_EPOCHS,
                                     patience=MLP_PATIENCE, lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY,
                                     batch_size=MLP_BATCH_SIZE, dropout_rate=MLP_DROPOUT)
print(f'V2 Val Acc: {fg_v2_va:.4f}')

# Test both variants
fg_mlp_v1.eval(); fg_mlp_v2.eval()
with torch.no_grad():
    v1_preds = fg_mlp_v1(torch.from_numpy(fg_v1_test).float().to(device)).argmax(1).cpu().numpy()
    v2_preds = fg_mlp_v2(torch.from_numpy(fg_v1_test).float().to(device)).argmax(1).cpu().numpy()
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
plt.tight_layout(); plt.savefig('fg_vocab_confusion_matrices.png', dpi=100, bbox_inches='tight'); plt.close()
print('Part (d) complete.')
sys.stdout.flush()

# ============================================================
# RESULTS SUMMARY
# ============================================================
print('\n' + '='*70)
print('                      RESULTS SUMMARY')
print('='*70)

print('\n--- Part (a): U-Net CNN ---')
print(f'  Best lambda: {best_lambda}')
print(f'  LR={LEARNING_RATE}, WD={WEIGHT_DECAY}, Dropout={DROPOUT_RATE}, BS={BATCH_SIZE}, Patience={PATIENCE}')
print(f'  Classification CCR: {cnn_ccr:.4f}')
print(f'  Segmentation mIoU: {cnn_miou:.4f} (BG:{cnn_iou_per_class[0]:.4f}, FG:{cnn_iou_per_class[1]:.4f})')
print(f'  Confusion Matrix:\n{cnn_cm}')

print('\n--- Part (b): BoF + MLP ---')
print(f'  Best K: {best_K}, M={M}')
print(f'  MLP: hidden={MLP_HIDDEN_DIM}, LR={MLP_LR}, WD={MLP_WEIGHT_DECAY}, Dropout={MLP_DROPOUT}, BS={MLP_BATCH_SIZE}, Patience={MLP_PATIENCE}')
for K in K_VALUES:
    print(f'  K={K} Val Acc: {mlp_results[K]["val_acc"]:.4f}')
print(f'  Test CCR (K={best_K}): {bof_ccr:.4f}')
print(f'  Confusion Matrix:\n{bof_cm}')

print('\n--- Part (c): BG Replacement ---')
print(f'  CNN: Orig={cnn_ccr:.4f} BG-Rep={bg_cnn_ccr:.4f} Drop={cnn_ccr-bg_cnn_ccr:.4f}')
print(f'  MLP: Orig={bof_ccr:.4f} BG-Rep={bg_bof_ccr:.4f} Drop={bof_ccr-bg_bof_ccr:.4f}')
print(f'  CNN BG CM:\n{bg_cnn_cm}')
print(f'  MLP BG CM:\n{bg_bof_cm}')

print('\n--- Part (d): FG-Guided Vocabulary ---')
print(f'  V1 (All SIFT, FG vocab) CCR: {fg_v1_ccr:.4f}')
print(f'  V2 (FG train, FG vocab) CCR: {fg_v2_ccr:.4f}')
print(f'  Standard BoF CCR: {bof_ccr:.4f}')
print(f'  V1 CM:\n{fg_v1_cm}')
print(f'  V2 CM:\n{fg_v2_cm}')

print('\n' + '='*70)

# Visualize samples
fig, axes = plt.subplots(3, 6, figsize=(18, 9))
for i in range(6):
    img, label, mask = train_dataset[i * 10]
    id_ = (img * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy()
    mn = mask.numpy()
    axes[0, i].imshow(id_); axes[0, i].set_title(CLASS_NAMES[label.item()][:10]); axes[0, i].axis('off')
    mv = np.zeros((*mn.shape, 3), dtype=np.float32)
    mv[mn==0]=[0.2,0.2,0.8]; mv[mn==1]=[0.2,0.8,0.2]; mv[mn==255]=[0.8,0.2,0.2]
    axes[1, i].imshow(mv); axes[1, i].set_title('Mask'); axes[1, i].axis('off')
    ov = id_.copy(); fg = (mn==1).astype(np.float32)
    ov = ov*0.6+np.stack([np.zeros_like(fg), fg*0.4, np.zeros_like(fg)], axis=-1)
    axes[2, i].imshow(np.clip(ov, 0, 1)); axes[2, i].set_title('Overlay'); axes[2, i].axis('off')
plt.suptitle('Sample Images with Masks', fontsize=14)
plt.tight_layout(); plt.savefig('samples_visualization.png', dpi=100, bbox_inches='tight'); plt.close()

# Final segmentation examples
unet_model.eval()
fig, axes = plt.subplots(3, 3, figsize=(12, 12))
for col in range(3):
    si = col * (len(test_dataset) // 3)
    img, label, mask = test_dataset[si]
    with torch.no_grad():
        co, so = unet_model(img.unsqueeze(0).to(device))
    pm = so.argmax(1).squeeze().cpu().numpy(); pc = co.argmax(1).item()
    id_ = (img * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy()
    mn = mask.numpy()
    axes[0, col].imshow(id_); axes[0, col].set_title(f'T:{CLASS_NAMES[label.item()][:10]}\nP:{CLASS_NAMES[pc][:10]}'); axes[0, col].axis('off')
    gt = np.zeros((*mn.shape, 3), dtype=np.float32)
    gt[mn==0]=[0.2,0.2,0.8]; gt[mn==1]=[0.2,0.8,0.2]; gt[mn==255]=[0.8,0.2,0.2]
    axes[1, col].imshow(gt); axes[1, col].set_title('GT'); axes[1, col].axis('off')
    pv = np.zeros((*pm.shape, 3), dtype=np.float32)
    pv[pm==0]=[0.2,0.2,0.8]; pv[pm==1]=[0.2,0.8,0.2]
    axes[2, col].imshow(pv); axes[2, col].set_title('Pred'); axes[2, col].axis('off')
plt.suptitle('Final Segmentation Examples', fontsize=14)
plt.tight_layout(); plt.savefig('final_segmentation_examples.png', dpi=100, bbox_inches='tight'); plt.close()

print('\nAll results and figures saved successfully!')
print('PIPELINE COMPLETE.')
