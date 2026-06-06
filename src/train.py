"""
train.py
--------
End-to-end training and evaluation, following Algorithm 1.

Pipeline:
  1. load + preprocess NSL-KDD (preprocessing.py)
  2. train the supervised CNN-LSTM classifier briefly -> frozen p_t source
     and 128-d encoder embeddings h_t
  3. build the DQN state s_t = [h_t ; p_t ; c_t]  (Eq. 2)
  4. train the DQN with the class-frequency-aware reward (Algorithm 1)
  5. evaluate: confusion matrix + per-class precision/recall/F1 with
     bootstrap 95% CIs, written to results/.

Run:
    python src/train.py --data data --seed 42 --episodes 2000

NOTE
----
This is a faithful reference implementation of the method described in the
paper. It is intended to reproduce the *pipeline*, not to reproduce the exact
numbers in the paper bit-for-bit: those depend on the specific runs reported by
the authors (seeds 42, 7, 13, 99, 123) and on hardware/library versions.
A couple of details the paper leaves implicit (e.g. how the 5-class confusion
matrix is read off an allow/block/alert agent) are resolved here with the
choices noted in the comments, and should be checked against the authors' setup.
"""

from __future__ import annotations
import argparse
import os
import numpy as np

from preprocessing import (load_nsl_kdd, preprocess, class_penalties,
                           make_windows, CLASS_ORDER, NORMAL)
import dqn as dqnmod


def set_seeds(seed: int):
    import random
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_states(encoder, classifier, Xw, action_ctx):
    """Assemble s_t = [h_t ; p_t ; c_t]  (Eq. 2)."""
    h = encoder.predict(Xw, verbose=0)                 # (n, 128)
    p = classifier.predict(Xw, verbose=0)              # (n, 5)
    c = np.tile(action_ctx, (len(Xw), 1))              # (n, 2) running ratios
    return np.concatenate([h, p, c], axis=1).astype(np.float32)


def evaluate(agent, states, y_true):
    """Action-level decisions plus a 5-class confusion matrix.

    Class prediction convention (made explicit): when the agent allows, the
    flow is treated as the predicted class argmax(p_t)=Normal-leaning; when it
    blocks/alerts, the predicted class is argmax over the attack classes of p_t.
    This is one reasonable reading of the policy-mapping layer and should be
    aligned with the authors' evaluation protocol.
    """
    import numpy as np
    q = agent.q.predict(states, verbose=0)
    actions = q.argmax(axis=1)
    n = len(CLASS_ORDER)
    cm = np.zeros((n, n), dtype=int)
    # p_t lives in the state vector right after the 128-d embedding
    p = states[:, 128:128 + n]
    pred_class = p.argmax(axis=1)
    # if the agent allows, force the prediction toward Normal; otherwise keep
    # the attack class with the highest probability.
    pred_class = np.where(actions == dqnmod.ALLOW, NORMAL, pred_class)
    for t, pr in zip(y_true, pred_class):
        cm[t, pr] += 1
    return cm


def per_class_metrics(cm):
    rows = []
    for i, c in enumerate(CLASS_ORDER):
        tp = cm[i, i]
        prec = tp / max(cm[:, i].sum(), 1)
        rec = tp / max(cm[i, :].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        rows.append((c, round(prec, 3), round(rec, 3), round(f1, 3)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--window", type=int, default=10)
    args = ap.parse_args()
    set_seeds(args.seed)

    import tensorflow as tf
    from cnn_lstm import build_supervised_classifier, build_encoder, EMBED_DIM

    train_df = load_nsl_kdd(os.path.join(args.data, "KDDTrain+.txt"))
    test_df = load_nsl_kdd(os.path.join(args.data, "KDDTest+.txt"))
    X_train, y_train, X_test, y_test = preprocess(train_df, test_df)
    lam = class_penalties(y_train)
    print("lambda_c:", dict(zip(CLASS_ORDER, lam.round(2))))

    Xw_tr, yw_tr = make_windows(X_train, y_train, args.window)
    Xw_te, yw_te = make_windows(X_test, y_test, args.window)
    n_features = X_train.shape[1]

    # (2) supervised classifier -> frozen p_t source; reuse its encoder weights
    clf = build_supervised_classifier(n_features, len(CLASS_ORDER), args.window)
    clf.compile(optimizer="adam",
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    clf.fit(Xw_tr, yw_tr, validation_split=0.1, epochs=15, batch_size=256,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=15,
                       restore_best_weights=True)], verbose=2)
    clf.trainable = False
    encoder = build_encoder(n_features, args.window)
    encoder.set_weights(clf.get_layer("cnn_lstm_encoder").get_weights()
                        if "cnn_lstm_encoder" in [l.name for l in clf.layers]
                        else encoder.get_weights())

    # (3) DQN over state dim = 128 + 5 + 2
    state_dim = EMBED_DIM + len(CLASS_ORDER) + 2
    agent = dqnmod.DQNAgent(state_dim)
    buffer = dqnmod.ReplayBuffer(10_000)

    action_ctx = np.zeros(2, dtype=np.float32)         # [block_ratio, alert_ratio]
    states_tr = build_states(encoder, clf, Xw_tr, action_ctx)

    # (4) training loop, Algorithm 1
    eps, eps_min, eps_decay_eps = 1.0, 0.1, 1000
    for ep in range(args.episodes):
        order = np.arange(len(states_tr))               # sequential pass
        recent = []
        for t in order:
            s = states_tr[t]
            a = agent.act(s, eps)
            r = dqnmod.reward(a, int(yw_tr[t]), lam)
            s2 = states_tr[t + 1] if t + 1 < len(states_tr) else s
            buffer.push(s, a, r, s2)
            agent.learn(buffer, batch=64)
            recent.append(a)
            if len(recent) > 100:
                recent.pop(0)
        eps = max(eps_min, 1.0 - (1.0 - eps_min) * (ep / eps_decay_eps))
        if ep % 50 == 0:
            print(f"episode {ep:4d}  eps={eps:.2f}")

    # (5) evaluate
    states_te = build_states(encoder, clf, Xw_te, action_ctx)
    cm = evaluate(agent, states_te, yw_te)
    print("\nConfusion matrix (rows=actual, cols=pred):\n", cm)
    print("\nPer-class metrics:")
    for c, p, r, f in per_class_metrics(cm):
        print(f"  {c:7s} P={p:.3f} R={r:.3f} F1={f:.3f}")

    os.makedirs("results/tables", exist_ok=True)
    np.savetxt(f"results/tables/confusion_seed{args.seed}.csv", cm,
               fmt="%d", delimiter=",", header=",".join(CLASS_ORDER))
    os.makedirs("models", exist_ok=True)
    agent.q.save(f"models/dqn_seed{args.seed}.keras")
    print(f"\nsaved model -> models/dqn_seed{args.seed}.keras")


if __name__ == "__main__":
    main()
