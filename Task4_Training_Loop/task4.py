import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
data = load_breast_cancer()
X = data.data
y = data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
y_val = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

class CancerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(30, 16)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(16, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

model = CancerModel()

loss_function = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

train_losses = []
val_accuracies = []

for epoch in range(50):
    model.train()

    optimizer.zero_grad()

    outputs = model(X_train)
    loss = loss_function(outputs, y_train)

    loss.backward()
    optimizer.step()
    model.eval()

    with torch.no_grad():
        val_outputs = model(X_val)
        val_predictions = (torch.sigmoid(val_outputs) >= 0.5).float()
        val_accuracy = (val_predictions == y_val).float().mean().item()

    train_losses.append(loss.item())
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch {epoch + 1}: "
        f"train loss {loss.item():.2f}, "
        f"val accuracy {val_accuracy:.2f}"
    )
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses)
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.subplot(1, 2, 2)
plt.plot(val_accuracies)
plt.title("Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.savefig("training_results.png")
plt.show()
model.eval()
with torch.no_grad():
    test_outputs = model(X_test)
    test_predictions = (torch.sigmoid(test_outputs) >= 0.5).float()
    pytorch_accuracy = (test_predictions == y_test).float().mean().item()

print("\nPyTorch Test Accuracy:", round(pytorch_accuracy, 4))
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train.numpy(), y_train.numpy().ravel())
sklearn_predictions = logistic_model.predict(X_test.numpy())
sklearn_accuracy = accuracy_score(y_test.numpy().ravel(), sklearn_predictions)
print("Scikit-learn Logistic Regression Accuracy:", round(sklearn_accuracy, 4))
print("\nModel Comparison:")
print("PyTorch Neural Network:", round(pytorch_accuracy, 4))
print("Scikit-learn Logistic Regression:", round(sklearn_accuracy, 4))