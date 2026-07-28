# -*- coding: utf-8 -*-
"""Acute Lymphoblastic Leukemia cell classifier.

Transfer-learning image classifier for ALL blood-cell microscopy images
(classes: Benign, Early, Pre, Pro) using ResNet50, plus a racing-accumulator
drift-diffusion decision model on the network logits. The CNN-plus-DDM approach
follows Holmes et al. (2019): softmax outputs become one-vs-rest log-odds that
drive per-class drift rates, yielding a decision and a simulated reaction time.
Drift comes from model confidence, not expert-graded difficulty, so no human
behavioral data is involved.

Dataset: place the segmented image set as archive.zip in the working
directory (extracts to ALL/Segmented/<class>/). See README for source and
license.
"""

# Portions adapted from the PyTorch "Transfer Learning for Computer Vision"
# tutorial by Sasank Chilamkurthy (License: BSD 3-Clause):
#   https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
# Specifically the imshow helper, the train_model loop, the augmentation
# transforms, and the fine-tune versus feature-extractor structure.
#
# The CNN-plus-DDM approach follows Holmes et al. (2019); the diffusion decision
# model itself follows Ratcliff and McKoon (2008). The four-class ALL adaptation
# and this implementation are the author's own. See README for full references.

# %% imports
import os
import copy
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, random_split, Dataset
import torch.backends.cudnn as cudnn
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt

cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using {device}")

# %% data
DATA_DIR = "ALL/Segmented"
if not os.path.isdir(DATA_DIR) and os.path.exists("archive.zip"):
    with zipfile.ZipFile("archive.zip", "r") as z:
        z.extractall("ALL")

data_transforms = {
    "train": transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    "val": transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
}


class TransformSubset(Dataset):
    """Subset of a base dataset that applies its own transform.

    Splitting one ImageFolder and then setting a shared transform applies the
    same transform to both splits. This keeps train and val transforms
    independent so augmentation is only applied to training.
    """

    def __init__(self, base, indices, transform):
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, label = self.base[self.indices[i]]
        return self.transform(img), label


base = datasets.ImageFolder(root=DATA_DIR)
class_names = base.classes
n = len(base)
n_train = int(0.8 * n)
train_sub, val_sub = random_split(
    range(n), [n_train, n - n_train],
    generator=torch.Generator().manual_seed(42),
)

train_ds = TransformSubset(base, train_sub.indices, data_transforms["train"])
val_ds = TransformSubset(base, val_sub.indices, data_transforms["val"])

dataloaders = {
    "train": DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0),
    "val": DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0),
}
dataset_sizes = {"train": len(train_ds), "val": len(val_ds)}
print(f"classes: {class_names}")
print(f"train: {dataset_sizes['train']}  val: {dataset_sizes['val']}")


# %% helpers
def imshow(inp, title=None):
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    plt.imshow(np.clip(std * inp + mean, 0, 1))
    if title is not None:
        plt.title(title)


def train_model(model, criterion, optimizer, scheduler, num_epochs=10):
    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    since = time.time()
    for epoch in range(num_epochs):
        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()
            running_loss, running_correct = 0.0, 0
            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                running_correct += torch.sum(preds == labels.data).item()
            if phase == "train":
                scheduler.step()
            history[f"{phase}_loss"].append(running_loss / dataset_sizes[phase])
            history[f"{phase}_acc"].append(running_correct / dataset_sizes[phase])
            if phase == "val" and history["val_acc"][-1] > best_acc:
                best_acc = history["val_acc"][-1]
                best_state = copy.deepcopy(model.state_dict())
        print(f"epoch {epoch + 1}/{num_epochs}  "
              f"train_loss {history['train_loss'][-1]:.4f}  "
              f"val_loss {history['val_loss'][-1]:.4f}  "
              f"val_acc {history['val_acc'][-1]:.4f}")
    print(f"done in {time.time() - since:.0f}s  best val acc {best_acc:.4f}")
    model.load_state_dict(best_state)
    return model, history


def build_resnet50(num_classes, feature_extract=False):
    model = models.resnet50(weights="IMAGENET1K_V1")
    if feature_extract:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


# %% fine-tuned model (all layers trainable)
criterion = nn.CrossEntropyLoss()

model_ft = build_resnet50(len(class_names), feature_extract=False)
optimizer_ft = optim.SGD(model_ft.parameters(), lr=0.001, momentum=0.9)
scheduler_ft = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)
model_ft, hist_ft = train_model(model_ft, criterion, optimizer_ft, scheduler_ft, num_epochs=10)


# %% feature-extractor model (only the final layer trainable)
model_conv = build_resnet50(len(class_names), feature_extract=True)
optimizer_conv = optim.SGD(model_conv.fc.parameters(), lr=0.001, momentum=0.9)
scheduler_conv = lr_scheduler.StepLR(optimizer_conv, step_size=2, gamma=0.09)
model_conv, hist_conv = train_model(model_conv, criterion, optimizer_conv, scheduler_conv, num_epochs=10)


# %% loss curves
epochs = range(1, len(hist_ft["train_loss"]) + 1)
plt.figure()
plt.plot(epochs, hist_ft["train_loss"], label="train")
plt.plot(epochs, hist_ft["val_loss"], label="val")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("fine-tuned resnet50 loss")
plt.legend()
plt.show()


# %% drift-diffusion decision model
def log_odds_one_vs_rest(logits):
    """Per-class drift rates v_i = log(p_i / (1 - p_i)) from softmax probs."""
    probs = F.softmax(logits, dim=-1).cpu().numpy()
    return np.log(probs / (1.0 - probs + 1e-8) + 1e-8)


def simulate_ddm_trial(logits, drift_fn, a=1.2, z_frac=0.5, t0=0.2,
                       s=1.0, dt=0.001, max_steps=5000):
    """One racing-accumulator decision across classes. Returns (choice, rt).

    Each class is a noisy evidence accumulator that races upward from a common
    start toward a single decision boundary a. The first class to cross wins,
    the sequential-sampling account of how a human reader reaches a call.
    Evidence is held at or above zero so a class cannot win by racing to a
    lower boundary. Drift rates come from the network logits.
    """
    vs = drift_fn(torch.from_numpy(logits))
    x = np.full_like(vs, z_frac * a, dtype=float)
    for step in range(max_steps):
        x += vs * dt + s * np.sqrt(dt) * np.random.randn(*x.shape)
        x = np.clip(x, 0.0, None)
        above = x >= a
        if above.any():
            idx = int(np.argmax(np.where(above, x, -np.inf)))
            return idx, t0 + step * dt
    return int(np.argmax(x)), t0 + max_steps * dt


def ddm_vs_network(model, loader, drift_fn=log_odds_one_vs_rest, ddm_params=None):
    """Compare the DDM choice against the network argmax over a loader.

    Reports how often the sequential-sampling process lands on the same class
    as the deterministic classifier, plus the mean simulated reaction time.
    This is the ML-versus-human-diagnosis comparison from the source paper.
    """
    ddm_params = ddm_params or {}
    model.eval()
    agree, total, rts = 0, 0, []
    with torch.no_grad():
        for inputs, _ in loader:
            for img in inputs:
                logits = model(img.unsqueeze(0).to(device)).squeeze(0)
                net = torch.argmax(logits).item()
                choice, rt = simulate_ddm_trial(logits.cpu().numpy(), drift_fn, **ddm_params)
                agree += int(choice == net)
                rts.append(rt)
                total += 1
    print(f"ddm vs network agreement: {agree / total:.3f} over {total} images")
    print(f"mean simulated rt: {np.mean(rts):.3f} s")
    return agree / total, float(np.mean(rts))


# %% run the comparison
ddm_params = {"a": 1.5, "z_frac": 0.5, "t0": 0.25, "s": 1.5, "dt": 0.001, "max_steps": 10000}
ddm_vs_network(model_conv, dataloaders["val"], ddm_params=ddm_params)


# %% single-image demo
demo_img, demo_label = val_ds[0]
model_conv.eval()
with torch.no_grad():
    demo_logits = model_conv(demo_img.unsqueeze(0).to(device)).squeeze(0)
net_choice = class_names[int(torch.argmax(demo_logits).item())]
ddm_choice, ddm_rt = simulate_ddm_trial(
    demo_logits.cpu().numpy(), log_odds_one_vs_rest, **ddm_params
)
plt.figure(figsize=(4, 4))
imshow(demo_img)
plt.title(f"net: {net_choice}  ddm: {class_names[ddm_choice]}  rt {ddm_rt:.2f}s\n"
          f"true: {class_names[demo_label]}")
plt.axis("off")
plt.show()
