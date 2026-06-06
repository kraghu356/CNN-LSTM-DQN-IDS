"""
preprocessing.py
----------------
Loading and preprocessing for NSL-KDD, matching Section 6.2 of the paper:

  * 41 features, 5 traffic classes (Normal, DoS, Probe, R2L, U2R)
  * categorical features (protocol_type, service, flag) -> one-hot
  * continuous features -> StandardScaler fitted on the TRAIN split only
  * NO oversampling / undersampling (all imbalance correction is in the reward)

It also computes the class-frequency miss penalties lambda_c = log(N / N_c)
used by the DQN reward (Eq. 4, Table 3).
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 41 NSL-KDD features + label + difficulty level (43 columns total)
NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]

# Standard NSL-KDD attack -> category mapping.
ATTACK_TO_CLASS = {
    "normal": "Normal",
    # DoS
    "neptune": "DoS", "back": "DoS", "land": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS", "processtable": "DoS",
    "udpstorm": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

CLASS_ORDER = ["Normal", "DoS", "Probe", "R2L", "U2R"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}


def load_nsl_kdd(path: str) -> pd.DataFrame:
    """Read a KDDTrain+/KDDTest+ .txt file and attach the 5-class label."""
    df = pd.read_csv(path, header=None, names=NSL_COLUMNS)
    df = df.drop(columns=["difficulty"])
    df["attack"] = df["label"].str.strip().map(ATTACK_TO_CLASS)
    unknown = df["attack"].isna().sum()
    if unknown:
        # any label not in the table is, by NSL-KDD convention, an attack;
        # keep the run honest by surfacing it rather than silently dropping.
        print(f"[preprocessing] {unknown} rows with unmapped labels -> 'R2L' fallback")
        df["attack"] = df["attack"].fillna("R2L")
    df["y"] = df["attack"].map(CLASS_TO_IDX).astype(int)
    return df.drop(columns=["label"])


def preprocess(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """One-hot the categoricals (train-aligned) and standardise the rest.

    Returns X_train, y_train, X_test, y_test as float32/int arrays.
    """
    y_train = train_df["y"].to_numpy()
    y_test = test_df["y"].to_numpy()

    train_x = pd.get_dummies(train_df.drop(columns=["attack", "y"]), columns=CATEGORICAL)
    test_x = pd.get_dummies(test_df.drop(columns=["attack", "y"]), columns=CATEGORICAL)
    # align test columns to train (unseen service values -> 0)
    test_x = test_x.reindex(columns=train_x.columns, fill_value=0)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_x.to_numpy(dtype=np.float32))
    X_test = scaler.transform(test_x.to_numpy(dtype=np.float32))
    return (X_train.astype(np.float32), y_train.astype(np.int64),
            X_test.astype(np.float32), y_test.astype(np.int64))


def class_penalties(y_train: np.ndarray) -> np.ndarray:
    """lambda_c = log(N / N_c) per class (Eq. 4). Returns array indexed by class."""
    N = len(y_train)
    lam = np.zeros(len(CLASS_ORDER), dtype=np.float32)
    for c in range(len(CLASS_ORDER)):
        n_c = max(int((y_train == c).sum()), 1)
        lam[c] = np.log(N / n_c)
    return lam


def make_windows(X: np.ndarray, y: np.ndarray, window: int = 10):
    """Build sliding windows of `window` consecutive flows for the LSTM.

    Returns Xw of shape (n - window + 1, window, n_features) and the label
    of the last flow in each window.
    """
    n = len(X)
    if n < window:
        raise ValueError("not enough rows for the requested window")
    Xw = np.stack([X[i:i + window] for i in range(n - window + 1)])
    yw = y[window - 1:]
    return Xw.astype(np.float32), yw.astype(np.int64)


if __name__ == "__main__":
    import sys
    train = load_nsl_kdd(sys.argv[1] if len(sys.argv) > 1 else "data/KDDTrain+.txt")
    print(train["attack"].value_counts())
    print("lambda_c:", dict(zip(CLASS_ORDER, class_penalties(train["y"].to_numpy()).round(2))))
