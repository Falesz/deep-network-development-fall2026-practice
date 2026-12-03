import pandas as pd
import torch
import torch.nn as nn

from binary_classifier import BinaryClassifier

# Load the dataset
data = pd.read_csv("binary_classified_data.csv", names = ["x", "y"]) # x is the input feature, y is the true output target

# Create pytorch tensors
x = torch.tensor(data["x"].values, dtype = torch.float32).view(-1, 1)
y = torch.tensor(data["y"].values, dtype = torch.float32).view(-1, 1)

# Create a model
model = BinaryClassifier()
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

# Training hyperparameters
num_of_epochs = 10000

# Training
for epoch in range(num_of_epochs):
    prediction = model(x)
    loss = loss_fn(prediction, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Test the model
print("Predictions:\n")
with torch.no_grad():
    for value in [x for x in range(0, 101, 5)]:
        probabilities = torch.sigmoid(model(torch.tensor([[float(value)]])))
        predictions = (probabilities > 0.5).float()
        print(f"{value} -> {predictions.item():.4f}")
