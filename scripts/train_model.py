import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

#loading data
df = pd.read_csv("Dataset/breathing_dataset.csv")

X = df.drop("label", axis=1).values
y = df["label"].astype("category").cat.codes.values

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)

#cnn
class CNN(nn.Module):

    def __init__(self, input_size, num_classes):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=2),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear((input_size-2)*32, num_classes)
        )

    def forward(self, x):
        return self.net(x)


#leave one participant out
participants = 5
size = len(X) // participants

all_preds = []
all_true = []

for i in range(participants):

    test_start = i * size
    test_end = (i+1) * size

    X_test = X[test_start:test_end]
    y_test = y[test_start:test_end]

    X_train = torch.cat([X[:test_start], X[test_end:]])
    y_train = torch.cat([y[:test_start], y[test_end:]])

    X_train = X_train.unsqueeze(1)
    X_test = X_test.unsqueeze(1)

    model = CNN(X.shape[1], len(torch.unique(y)))

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    #training the model
    for epoch in range(20):

        optimizer.zero_grad()

        out = model(X_train)
        loss = loss_fn(out, y_train)

        loss.backward()
        optimizer.step()

    #testing
    preds = model(X_test).argmax(dim=1)

    all_preds.extend(preds.numpy())
    all_true.extend(y_test.numpy())


print("Accuracy:", accuracy_score(all_true, all_preds))
print("Precision:", precision_score(all_true, all_preds, average="weighted", zero_division=0))
print("Recall:", recall_score(all_true, all_preds, average="weighted"))
print("Confusion Matrix:\n", confusion_matrix(all_true, all_preds))