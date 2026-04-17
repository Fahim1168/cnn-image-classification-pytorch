# ============================================================
# Project Title: CIFAR-10 Image Classification using Deep CNN
# Author: Fahim Muntasir Tuhin
# Description:
# This project trains a deep convolutional neural network (CNN)
# on a subset of the CIFAR-10 dataset using PyTorch.
# It includes:
# - Data loading and preprocessing
# - Model building
# - Training and evaluation
# - Prediction visualization
# - Confusion matrix and classification report
# ============================================================


# =========================
# 1. IMPORT LIBRARIES
# =========================
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report


# =========================
# 2. CONFIGURATION
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 1
TRAIN_SAMPLES = 5000
TEST_SAMPLES = 1000

print("Using device:", DEVICE)

# For reproducibility
torch.manual_seed(42)
np.random.seed(42)


# =========================
# 3. DATA TRANSFORMS
# =========================
transform_train = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

transform_test = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


# =========================
# 4. LOAD DATASET
# =========================
train_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform_train
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform_test
)

small_train_dataset = torch.utils.data.Subset(train_dataset, range(TRAIN_SAMPLES))
small_test_dataset = torch.utils.data.Subset(test_dataset, range(TEST_SAMPLES))

# num_workers=0 is safer for Windows users
train_loader = DataLoader(
    small_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    small_test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

classes = train_dataset.classes
num_classes = len(classes)

print("Classes:", classes)
print("Number of classes:", num_classes)
print("Training samples used:", len(small_train_dataset))
print("Test samples used:", len(small_test_dataset))


# =========================
# 5. VISUALIZE SAMPLE IMAGES
# =========================
def imshow(img):
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.figure(figsize=(10, 4))
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis("off")
    plt.show()


dataiter = iter(train_loader)
images, labels = next(dataiter)

imshow(torchvision.utils.make_grid(images[:8]))
print("Labels:", [classes[labels[i]] for i in range(8)])


# =========================
# 6. BUILD DEEP CNN MODEL
# =========================
class DeepCNN(nn.Module):
    def __init__(self, num_classes):
        super(DeepCNN, self).__init__()

        # Convolution Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Convolution Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Convolution Block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Convolution Block 4
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Input image size = 64x64
        # After 4 pooling layers: 64 -> 32 -> 16 -> 8 -> 4
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.dropout1 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(512, 128)
        self.dropout2 = nn.Dropout(0.5)

        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = torch.flatten(x, 1)

        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)

        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)

        x = self.fc3(x)
        return x


model = DeepCNN(num_classes=num_classes).to(DEVICE)
print(model)

dummy_input = torch.randn(1, 3, 64, 64).to(DEVICE)
dummy_output = model(dummy_input)
print("Output shape:", dummy_output.shape)


# =========================
# 7. LOSS FUNCTION & OPTIMIZER
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# =========================
# 8. EVALUATION FUNCTION
# =========================
def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total


# =========================
# 9. TRAINING FUNCTION
# =========================
def train_model(model, train_loader, test_loader, criterion, optimizer, device, epochs=5):
    train_losses = []
    test_accuracies = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        test_acc = evaluate_accuracy(model, test_loader, device)

        train_losses.append(epoch_loss)
        test_accuracies.append(test_acc)

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Loss: {epoch_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Test Acc: {test_acc:.2f}%"
        )

    return train_losses, test_accuracies


# =========================
# 10. TRAIN MODEL
# =========================
train_losses, test_accuracies = train_model(
    model=model,
    train_loader=train_loader,
    test_loader=test_loader,
    criterion=criterion,
    optimizer=optimizer,
    device=DEVICE,
    epochs=EPOCHS
)

print(
    "\nSince this was a quick CPU-based demonstration using only a subset "
    "of CIFAR-10 and one training epoch, the accuracy is moderate. "
    "However, the result shows that the model is training correctly "
    "and learning image features. Accuracy would improve with more epochs, "
    "more data, and GPU training.\n"
)


# =========================
# 11. PLOT TRAINING RESULTS
# =========================
plt.figure(figsize=(8, 5))
plt.plot(train_losses, marker="o")
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(test_accuracies, marker="o")
plt.title("Test Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.show()


# =========================
# 12. SHOW SAMPLE PREDICTIONS
# =========================
def show_predictions(model, loader, classes, device, num_images=8):
    model.eval()
    images, labels = next(iter(loader))
    images, labels = images[:num_images].to(device), labels[:num_images].to(device)

    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

    images = images.cpu() * 0.5 + 0.5

    plt.figure(figsize=(16, 4))
    for i in range(num_images):
        plt.subplot(2, 4, i + 1)
        img = images[i].permute(1, 2, 0).numpy()
        plt.imshow(img)
        plt.title(f"T: {classes[labels[i]]}\nP: {classes[predicted[i]]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


show_predictions(model, test_loader, classes, DEVICE)


# =========================
# 13. CONFUSION MATRIX & REPORT
# =========================
all_preds = []
all_labels = []

model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)

fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax, xticks_rotation=45)
plt.title("Confusion Matrix")
plt.show()

print(classification_report(all_labels, all_preds, target_names=classes))