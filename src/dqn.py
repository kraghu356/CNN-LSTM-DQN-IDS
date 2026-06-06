"""
dqn.py
------
DQN agent and the class-frequency-aware reward (Sections 3.4, 3.5, 5.3).

  * actions: 0=allow, 1=block, 2=alert
  * reward (Eq. 3):  +alpha TP, +beta TN, -lambda_c miss, -phi FP
  * Q-network: Dense(256, relu) -> Dense(3)   (Eq. 9)
  * Huber loss (kappa=1.0), target network synced every 500 steps,
    experience replay (10k), Adam(1e-3), gamma=0.99, epsilon 1.0 -> 0.1.

Hyperparameters mirror Table 2.
"""

from __future__ import annotations
import random
from collections import deque
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input, optimizers, losses

ALLOW, BLOCK, ALERT = 0, 1, 2
N_ACTIONS = 3

# reward constants (Table 2)
ALPHA = 5.0   # true positive
BETA = 2.0    # true negative
PHI = 3.0     # false positive
NORMAL = 0    # class index of "Normal"


def reward(action: int, true_class: int, lam: np.ndarray) -> float:
    """Class-frequency-aware reward, Eq. (3)."""
    is_attack = true_class != NORMAL
    if action in (BLOCK, ALERT) and is_attack:        # true positive
        return ALPHA
    if action == ALLOW and not is_attack:             # true negative
        return BETA
    if action == ALLOW and is_attack:                 # miss
        return -float(lam[true_class])
    if action in (BLOCK, ALERT) and not is_attack:    # false positive
        return -PHI
    return 0.0


class ReplayBuffer:
    def __init__(self, capacity: int = 10_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2):
        self.buf.append((s, a, r, s2))

    def sample(self, batch: int):
        items = random.sample(self.buf, batch)
        s, a, r, s2 = map(np.array, zip(*items))
        return (s.astype(np.float32), a.astype(np.int64),
                r.astype(np.float32), s2.astype(np.float32))

    def __len__(self):
        return len(self.buf)


def build_q_network(state_dim: int) -> Model:
    """Two fully connected layers, Eq. (9)."""
    inp = Input(shape=(state_dim,))
    x = layers.Dense(256, activation="relu")(inp)
    out = layers.Dense(N_ACTIONS)(x)
    return Model(inp, out, name="q_network")


class DQNAgent:
    def __init__(self, state_dim: int, gamma: float = 0.99, lr: float = 1e-3,
                 target_sync: int = 500, kappa: float = 1.0):
        self.q = build_q_network(state_dim)
        self.target = build_q_network(state_dim)
        self.target.set_weights(self.q.get_weights())
        self.opt = optimizers.Adam(lr)
        self.huber = losses.Huber(delta=kappa)
        self.gamma = gamma
        self.target_sync = target_sync
        self.steps = 0

    def act(self, state: np.ndarray, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(N_ACTIONS)
        q = self.q(state[None, :], training=False).numpy()[0]
        return int(np.argmax(q))

    @tf.function
    def _train_step(self, s, a, r, s2):
        q_next = tf.reduce_max(self.target(s2, training=False), axis=1)
        y = r + self.gamma * q_next                       # Eq. (6)
        with tf.GradientTape() as tape:
            q_all = self.q(s, training=True)
            idx = tf.stack([tf.range(tf.shape(a)[0]), a], axis=1)
            q_sa = tf.gather_nd(q_all, idx)
            loss = self.huber(y, q_sa)                     # Eq. (7)
        grads = tape.gradient(loss, self.q.trainable_variables)
        self.opt.apply_gradients(zip(grads, self.q.trainable_variables))
        return loss

    def learn(self, buffer: ReplayBuffer, batch: int = 64):
        if len(buffer) < batch:
            return None
        s, a, r, s2 = buffer.sample(batch)
        loss = self._train_step(tf.constant(s), tf.constant(a),
                                tf.constant(r), tf.constant(s2))
        self.steps += 1
        if self.steps % self.target_sync == 0:            # target sync
            self.target.set_weights(self.q.get_weights())
        return float(loss)
