import torch
import torch.nn as nn
class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(16, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.layer2 = nn.Linear(32, 3)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)

        return x
    
model = MLP()
print("Model:")
print(model)
total_params = sum(p.numel() for p in model.parameters())
print("\nTotal Parameters:", total_params)
embedding = nn.Embedding(10, 4)
indices = torch.tensor([1, 2, 3, 4])
output = embedding(indices)
print("\nEmbedding Output:")
print(output)
print("Embedding Output Shape:", output.shape)
batch_norm = nn.BatchNorm1d(16)
data = torch.randn(8, 16)
result = batch_norm(data)
print("\nBatch Normalization Output Shape:")
print(result.shape)
print("\nMean per feature:")
print(result.mean(dim=0))
print("\nStandard Deviation per feature:")
print(result.std(dim=0, unbiased=False))
model.train()
print("\nTraining Mode:", model.training)
model.eval()
print("Evaluation Mode:", model.training)

print("1. model.train() enables training mode and dropout.")
print("2. model.eval() disables dropout during evaluation.")
print("3. BatchNorm uses batch statistics in training and running statistics in evaluation.")
