from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import torch.nn as nn

labels = pd.read_csv("../anomaly/data/header.csv")["0"].tolist()
train = np.load("../anomaly/data/raw_train.npy")
deduped_train = pd.DataFrame(train, columns = labels).drop_duplicates()

class_names = {0:"Analysis", 1:"Backdoor", 2:"DoS", 3:"Exploits", 4:"Fuzzers",
               5:"Generic", 6:"Normal", 7:"Reconnaissance", 8:"Shellcode", 9:"Worms"}


deduped_train["attack_cat"] = deduped_train["attack_cat"].astype(int)
deduped_train["attack_name"] = deduped_train["attack_cat"].map(class_names)
deduped_train["is_attack"] = (deduped_train["attack_cat"] != 6).astype(int)

X = deduped_train.drop(columns = ["is_attack", "attack_cat", "attack_name"])

x_train, x_test, y_train, y_test = train_test_split(X, deduped_train["attack_cat"], stratify = deduped_train["attack_cat"], random_state = 42, test_size = .2)
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)
print(X.skew())
