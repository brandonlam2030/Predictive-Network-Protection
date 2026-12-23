from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import torch.nn as nn
import torch

labels = pd.read_csv("../anomaly/data/header.csv")["0"].tolist()
train = np.load("../anomaly/data/raw_train.npy")
deduped_train = pd.DataFrame(train, columns = labels).drop_duplicates()

class_names = {0:"Analysis", 1:"Backdoor", 2:"DoS", 3:"Exploits", 4:"Fuzzers",
               5:"Generic", 6:"Normal", 7:"Reconnaissance", 8:"Shellcode", 9:"Worms"}


deduped_train["attack_cat"] = deduped_train["attack_cat"].astype(int)
deduped_train["attack_name"] = deduped_train["attack_cat"].map(class_names)
deduped_train["is_attack"] = (deduped_train["attack_cat"] != 6).astype(int)

X = deduped_train.drop(columns = ["is_attack", "attack_cat", "attack_name"])

encode = ["proto", "service", "state",  "is_ftp_login"]
print(X["is_ftp_login"].value_counts())

X = X.apply(lambda x: np.log1p(x) if x.name not in encode else x)
X = pd.get_dummies(X, columns = encode, drop_first = True)

x_train, x_test, y_train, y_test = train_test_split(X, deduped_train["attack_cat"], stratify = deduped_train["attack_cat"], random_state = 42, test_size = .2)

x_train = x_train.to_numpy(dtype = "float32")
y_train = y_train.to_numpy(dtype = "float32")

x_test = x_test.to_numpy(dtype = "float32")
y_test = y_test.to_numpy(dtype = "float32")

scaler = StandardScaler()

scaler.fit(x_train)
scaler.transform(x_test)


x_train_t = torch.tensor(x_train, dtype = torch.float32)
x_test_t = torch.tensor(x_test, dtype = torch.float32)

y_train_t = torch.tensor(y_train, dtype = torch.float32)
y_test_t = torch.tensor(y_test, dtype = torch.float32)


# model = nn.Sequential(
#     nn.Linear(),
#     nn.ReLU(),
#     nn.Linear()
# )

# loss_fn = nn.MSELoss()
# learning_rate = 0.01
# optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)

# epochs = 100
# for epoch in range(epochs):
#     pred = model(x_train_t)

#     loss = loss_fn(pred, y_train_t)

#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()





