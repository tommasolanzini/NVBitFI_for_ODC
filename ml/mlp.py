# Multi-layer perceptron (PyTorch, CPU) for ml/cv.py. General: no dependence on the GPU under
# test nor on the feature names.
#
#   cross_val(functools.partial(mlp.MLP, hidden=mlp.ARCH["A"]), X, y, groups, k)
#
# One MLP object = len(seeds) networks trained on the same rows; predict_proba is the mean of
# their probabilities. embed() returns the output of the last hidden layer (after ReLU), one
# embedding per seed: the spaces of different seeds are not comparable and must not be averaged.
#
# Preprocessing, estimated on the fit rows only (not on the held-out sites nor on the test fold):
#   - columns with values in {0, 1} (flags, one-hot): unchanged; missing -> 0
#   - the others: (x - mean) / std of the present values, clipped to +-CLIP; missing -> 0, i.e. the mean
#   - one present/absent indicator for each column that has missing values in the fit rows
# Training: cross-entropy weighted by the sample weights, Adam, early stopping on the weighted
# loss of the held-out sites, best weights kept. The seeds are trained in parallel processes, one
# thread each (the networks are small), so the result does not depend on the number of cores.

import numpy as np
import joblib
import torch
from torch import nn

ARCH = {"A": (128, 64), "B": (128, 64, 32)}  # hidden layers; the last one is the embedding
DROPOUT = 0.2
LR, WEIGHT_DECAY, BATCH = 1e-3, 1e-4, 256
MAX_EPOCHS, PATIENCE = 200, 10
SEEDS = (0, 1, 2, 3, 4)
CLIP = 5.0


class Preprocessor:
	def fit(self, X):
		A = np.asarray(X, dtype=np.float64)
		miss = np.isnan(A)
		self.has_missing = miss.any(0)
		self.binary = np.array([np.isin(A[~m, j], (0.0, 1.0)).all() for j, m in enumerate(miss.T)])
		self.mean, self.std = np.zeros(A.shape[1]), np.ones(A.shape[1])
		for j in np.flatnonzero(~self.binary):
			v = A[~miss[:, j], j]
			self.mean[j], s = v.mean(), v.std()
			self.std[j] = s if s > 0 else 1.0
		return self

	def transform(self, X):
		A = np.asarray(X, dtype=np.float64)
		miss = np.isnan(A)
		Z = (A - self.mean) / self.std
		Z[:, ~self.binary] = np.clip(Z[:, ~self.binary], -CLIP, CLIP)
		Z[miss] = 0.0
		return torch.from_numpy(np.hstack([Z, ~miss[:, self.has_missing]]).astype(np.float32))


class Net(nn.Module):
	def __init__(self, n_in, hidden, k):
		super().__init__()
		layers = []
		for a, b in zip((n_in,) + tuple(hidden[:-1]), hidden):
			layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(DROPOUT)]
		self.body, self.head = nn.Sequential(*layers), nn.Linear(hidden[-1], k)

	def forward(self, x):
		return self.head(self.body(x))


def train_net(seed, hidden, k, *data):
	"""One network; returns (best weights, its epoch, its validation loss)."""
	torch.set_num_threads(1)
	X, y, w, Xv, yv, wv = (torch.from_numpy(np.array(a)) for a in data)
	torch.manual_seed(seed)
	net = Net(X.shape[1], hidden, k)
	opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
	ce = nn.CrossEntropyLoss(reduction="none")
	best, best_epoch, state = np.inf, 0, None
	for epoch in range(1, MAX_EPOCHS + 1):
		net.train()
		for b in torch.randperm(len(X)).split(BATCH):
			opt.zero_grad()
			(w[b] * ce(net(X[b]), y[b])).mean().backward()
			opt.step()
		net.eval()
		with torch.no_grad():
			loss = float((wv * ce(net(Xv), yv)).mean())
		if not np.isfinite(loss):
			raise FloatingPointError("validation loss %s at epoch %d, seed %d" % (loss, epoch, seed))
		if loss < best:
			best, best_epoch, state = loss, epoch, {n: t.clone() for n, t in net.state_dict().items()}
		elif epoch - best_epoch >= PATIENCE:
			break
	return state, best_epoch, best


class MLP:
	def __init__(self, k, hidden=ARCH["A"], seeds=SEEDS):
		self.k, self.hidden, self.seeds = k, tuple(hidden), tuple(seeds)

	def fit(self, X, y, w, X_val, y_val, w_val):
		self.prep = Preprocessor().fit(X)
		data = (self.prep.transform(X).numpy(), np.asarray(y, np.int64), np.asarray(w, np.float32),
			self.prep.transform(X_val).numpy(), np.asarray(y_val, np.int64), np.asarray(w_val, np.float32))
		res = joblib.Parallel(n_jobs=min(len(self.seeds), joblib.cpu_count()))(
			joblib.delayed(train_net)(s, self.hidden, self.k, *data) for s in self.seeds)
		self.best_iteration, self.val_loss = [r[1] for r in res], [r[2] for r in res]
		self.nets = [self._net(data[0].shape[1], r[0]) for r in res]
		return self

	def _net(self, n_in, state):
		net = Net(n_in, self.hidden, self.k)
		net.load_state_dict(state)
		return net.eval()

	def predict_proba(self, X):
		Z = self.prep.transform(X)
		with torch.no_grad():
			P = np.mean([torch.softmax(n(Z).double(), 1).numpy() for n in self.nets], 0)
		return P / P.sum(1, keepdims=True)

	def embed(self, X):
		"""(rows, seeds, hidden[-1]) float32."""
		Z = self.prep.transform(X)
		with torch.no_grad():
			return np.stack([n.body(Z).numpy() for n in self.nets], 1)

	def state(self):
		"""Everything needed to rebuild the model (torch.save)."""
		return {"k": self.k, "hidden": self.hidden, "seeds": self.seeds, "prep": vars(self.prep),
			"nets": [n.state_dict() for n in self.nets], "epochs": self.best_iteration, "val_loss": self.val_loss}

	@classmethod
	def from_state(cls, d):
		m = cls(d["k"], d["hidden"], d["seeds"])
		m.prep = Preprocessor()
		vars(m.prep).update(d["prep"])
		m.best_iteration, m.val_loss = d["epochs"], d["val_loss"]
		n_in = len(m.prep.mean) + int(m.prep.has_missing.sum())
		m.nets = [m._net(n_in, s) for s in d["nets"]]
		return m
