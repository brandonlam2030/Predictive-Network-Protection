from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report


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

x_train, x_test, y_train, y_test = train_test_split(X, deduped_train["is_attack"], stratify = deduped_train["attack_cat"], random_state = 42, test_size = .2)

scaler = StandardScaler().fit(x_train[num_cols])

x_train[num_cols] = scaler.transform(x_train[num_cols])
x_test[num_cols] = scaler.transform(x_test[num_cols])

log_reg = LogisticRegression(max_iter = 1000).fit(x_train, y_train)
print("logistic regression:", accuracy_score(y_test, log_reg.predict(x_test)))

rand_for = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42).fit(x_train, y_train)
print("random forest:", accuracy_score(y_test, rand_for.predict(x_test)))

print(classification_report(y_test, rand_for.predict(x_test), target_names=["Normal", "Attack"]))





