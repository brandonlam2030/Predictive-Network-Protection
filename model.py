from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import torch.nn as nn
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier


labels = pd.read_csv("../anomaly/data/header.csv")["0"].tolist()
train = np.load("../anomaly/data/raw_train.npy")
deduped_train = pd.DataFrame(train, columns = labels).drop_duplicates()

class_names = {0:"Analysis", 1:"Backdoor", 2:"DoS", 3:"Exploits", 4:"Fuzzers",
               5:"Generic", 6:"Normal", 7:"Reconnaissance", 8:"Shellcode", 9:"Worms"}


deduped_train["attack_cat"] = deduped_train["attack_cat"].astype(int)
deduped_train["attack_name"] = deduped_train["attack_cat"].map(class_names)
deduped_train["is_attack"] = (deduped_train["attack_cat"] != 6).astype(int)

X = deduped_train.drop(columns = ["is_attack", "attack_cat", "attack_name"])

encode = ["proto", "service", "state", "is_sm_ips_ports", "is_ftp_login"]
num_cols = [c for c in X.columns if c not in encode] 

X = X.apply(lambda x: np.log1p(x) if x.name not in encode else x)
X = pd.get_dummies(X, columns = encode, drop_first = True)

x_train, x_test, y_train, y_test = train_test_split(X, deduped_train["attack_cat"], stratify = deduped_train["attack_cat"], random_state = 42, test_size = .2)

scaler = StandardScaler().fit(x_train[num_cols])

x_train[num_cols] = scaler.transform(x_train[num_cols])
x_test[num_cols] = scaler.transform(x_test[num_cols])


x_train = x_train.to_numpy(dtype = "float32")
y_train = y_train.to_numpy(dtype = "int64")

x_test = x_test.to_numpy(dtype = "float32")
y_test = y_test.to_numpy(dtype = "int64")


x_train_t = torch.tensor(x_train, dtype = torch.float32)
x_test_t = torch.tensor(x_test, dtype = torch.float32)

y_train_t = torch.tensor(y_train, dtype = torch.long)
y_test_t = torch.tensor(y_test, dtype = torch.long)


dataset = TensorDataset(x_train_t, y_train_t)
loader = DataLoader(dataset, batch_size = 256, shuffle = True)

model = nn.Sequential(
    nn.Linear(x_train_t.shape[1], 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64,32),
    nn.ReLU(),
    nn.Linear(32,10)
)

loss_fn = nn.CrossEntropyLoss()
learning_rate = 0.001
optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)

epochs = 80
for epoch in range(epochs):
    running = 0.0
    for x_batch, y_batch in loader:
        pred = model(x_batch)

    
        loss = loss_fn(pred, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running += loss.item() * len(x_batch)

    with torch.no_grad():
        logits = model(x_test_t)
        val_loss = loss_fn(logits, y_test_t).item()
        val_acc = (logits.argmax(dim = 1) == y_test_t).float().mean().item()

    print(f"Epoch {epoch:02d}: train {running/len(x_train_t):.4f} | val {val_loss:.4f} | val acc {val_acc:.3f}")

model.eval()
with torch.no_grad():
    score = model(x_test_t)
    prob = torch.softmax(score, dim = 1)
    p_attack = 1 - prob[:,6]

flag = p_attack > 0.5
attack_types = prob[flag].argmax(dim = 1)

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

model.eval()
with torch.no_grad():
    score = model(x_test_t)                 

pred = score.argmax(dim=1).numpy()          

print(classification_report(y_test, pred, target_names=list(class_names.values()), zero_division=0, digits=3))
print(confusion_matrix(y_test, pred))

forest10 = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
forest10.fit(x_train, y_train.astype(int))     

print(classification_report(y_test, forest10.predict(x_test), target_names=list(class_names.values()), zero_division=0, digits=3))