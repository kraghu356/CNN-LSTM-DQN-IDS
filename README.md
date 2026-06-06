# Class-Frequency-Aware Deep Reinforcement Learning for Imbalanced Network Intrusion Detection

Reference implementation for the paper *"Class-Frequency-Aware Deep
Reinforcement Learning for Imbalanced Network Intrusion Detection"*
(CNN–LSTM–DQN IDS).

The method embeds the class-imbalance correction in the **reward** of a Deep
Q-Network rather than in the data or the loss. A CNN–LSTM encoder turns each
network flow into a 128-dimensional embedding, and a DQN maps that embedding to
one of three security actions — *allow*, *block*, or *alert*. Missing an attack
of class `c` costs the agent a class-frequency-adaptive penalty

```
lambda_c = log(N / N_c)
```

so rare, high-severity classes (R2L, U2R) are penalised most when missed.

## Repository structure

```
CNN-LSTM-DQN-IDS/
├── data/                 # datasets go here (git-ignored; see data/README.md)
│   └── README.md
├── src/
│   ├── preprocessing.py  # NSL-KDD loading, encoding, lambda_c = log(N/N_c)
│   ├── cnn_lstm.py        # CNN–LSTM encoder + supervised classifier (p_t)
│   ├── dqn.py             # DQN agent, replay buffer, reward (Eq. 3)
│   ├── train.py           # end-to-end training/eval (Algorithm 1)
│   └── make_figures.py    # regenerates the paper figures from reported metrics
├── results/
│   ├── figures/           # figures used in the paper (PNG + PDF)
│   └── tables/            # reported metrics as CSV
├── models/                # trained checkpoints (git-ignored)
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt
```

The GPU TensorFlow 2.16 build expects CUDA 12.2 / cuDNN 8.9. CPU-only also works.

## Datasets

Download NSL-KDD and CICIDS2017 and place the files under `data/`
(see [`data/README.md`](data/README.md)).

- NSL-KDD: https://www.unb.ca/cic/datasets/nsl.html
- CICIDS2017: https://www.unb.ca/cic/datasets/ids-2017.html

## Usage

Train and evaluate on NSL-KDD for a single seed:

```bash
python src/train.py --data data --seed 42 --episodes 2000
```

The paper reports results over seeds `42, 7, 13, 99, 123`. Re-create the figures
from the reported metrics:

```bash
python src/make_figures.py        # writes PNG/PDF into the working directory
```

Key hyperparameters (Table 2): Adam `1e-3`, gamma `0.99`, replay buffer `10,000`,
minibatch `64`, target sync every `500` steps, epsilon `1.0 -> 0.1` over `1,000`
episodes, Huber clipping `1.0`, reward `alpha=5, beta=2, phi=3`.

## Reproducibility notes

`src/` is a faithful implementation of the method as described in the paper.
It is meant to reproduce the **pipeline**; the exact numbers in the paper come
from the authors' specific runs (the five seeds above) and depend on hardware
and library versions, so a fresh run will land close to but not bit-for-bit on
the published figures. Where the paper leaves an implementation detail implicit
(for example, how the five-class confusion matrix is read off an
allow/block/alert agent), the code resolves it with a choice documented in the
comments. The CSVs in `results/tables/` are the metrics reported in the paper.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{raghavendra2026classfreq,
  title   = {Class-Frequency-Aware Deep Reinforcement Learning for Imbalanced Network Intrusion Detection},
  author  = {Raghavendra K and Ramisetty, Srividya and Kumar M, Manoj and Hemanth S R},
  journal = {Journal of Information Security and Applications},
  year    = {2026},
  note    = {Under review}
}
```

## License

Released under the [MIT License](LICENSE).
