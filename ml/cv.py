# Cross-validation scaffolding of stage 1, independent of the model and of the GPU.
#
# Folds grouped by static site (StratifiedGroupKFold, SEED), an inner part of each training fold
# (one sixth, also grouped by site) held out for early stopping, balanced class weights,
# out-of-fold (OOF) probabilities, metrics, site bootstrap. No training code: a model is
# anything built by a model_factory with
#
#   model = model_factory(k)                       k = number of classes, y coded 0..k-1
#   model.fit(X, y, w, X_val, y_val, w_val)        w: sample weights; *_val: the held-out sites
#   model.predict_proba(X) -> array (rows, k)
#   model.best_iteration                           optional, collected in CVResult.iters
#
# Models: ml/gbdt.py (LightGBM). Users: ml/blackwell/train_*.py, ml/orin/orin_blackbox_prelim.py.
#
#   r = cross_val(gbdt.GBDT, X, y, groups, k)      r.proba, r.fold, r.iters, r.models, r.splits
#
# Every split is a Split(fit, val, test) of row positions, so that a model can be calibrated on
# the held-out sites (val) after the fit, without touching the test fold.

import collections, dataclasses
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 0
N_FOLDS = 5
INNER_FOLDS = 6  # one sixth of each training fold, grouped by site, for early stopping

Split = collections.namedtuple("Split", "fit val test")


# ---------------------------------------------------------------- labels, weights, folds
def encode(labels, classes):
	"""Class names -> codes 0..k-1, in the order of classes."""
	return labels.map({c: i for i, c in enumerate(classes)}).to_numpy()


def balanced_weights(y, k):
	counts = np.bincount(y, minlength=k).astype(float)
	w = np.zeros(k)
	present = counts > 0
	w[present] = len(y) / (present.sum() * counts[present])
	return w[y]


def site_folds(y, groups, n_splits=N_FOLDS, seed=SEED):
	"""Outer folds: list of (train, test) row positions, stratified by class, grouped by site."""
	sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
	return list(sgkf.split(np.zeros(len(y)), y, groups))


def inner_split(y, groups, n_splits=INNER_FOLDS, seed=SEED):
	"""(fit, val) row positions: val is a site-grouped, stratified 1/n_splits of the rows."""
	return next(iter(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups)))


# ---------------------------------------------------------------- training loop
@dataclasses.dataclass
class CVResult:
	proba: np.ndarray  # (rows, k) out-of-fold probabilities, NaN on rows of no test fold
	fold: np.ndarray   # test fold of each row, -1 if none
	iters: list        # best_iteration of each model (None if it has none)
	models: list
	splits: list       # Split per fold


def fit_split(model_factory, X, y, k, fit, val):
	"""One model trained on the rows fit, early stopping on the rows val, weights balanced in each."""
	m = model_factory(k)
	m.fit(X.iloc[fit], y[fit], balanced_weights(y[fit], k), X.iloc[val], y[val], balanced_weights(y[val], k))
	return m


def fit_early_stop(model_factory, X, y, groups, k):
	"""One model on all of (X, y), early stopping on its own inner split."""
	return fit_split(model_factory, X, y, k, *inner_split(y, groups))


def cross_val(model_factory, X, y, groups, k, folds=None):
	"""Out-of-fold probabilities of the models trained on each fold.
	X: DataFrame; y: codes 0..k-1; groups: site of each row; folds: (train, test) pairs, default
	site_folds(y, groups). The inner split of a fold is the same for every model."""
	proba = np.full((len(X), k), np.nan)
	fold = np.full(len(X), -1)
	models, splits = [], []
	for f, (tr, te) in enumerate(site_folds(y, groups) if folds is None else folds):
		a, b = inner_split(y[tr], groups[tr])
		s = Split(tr[a], tr[b], te)
		m = fit_split(model_factory, X, y, k, s.fit, s.val)
		proba[te] = m.predict_proba(X.iloc[te])
		fold[te] = f
		models.append(m)
		splits.append(s)
	return CVResult(proba, fold, [getattr(m, "best_iteration", None) for m in models], models, splits)


# ---------------------------------------------------------------- metrics
def metrics(y_true, y_pred, classes):
	"""Macro-F1 over the classes present in y_true, accuracy, row-normalised confusion."""
	present = [c for c in classes if (y_true == c).any()]
	cm = confusion_matrix(y_true, y_pred, labels=classes).astype(float)
	rows = cm.sum(1, keepdims=True)
	cmn = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
	return {"n": int(len(y_true)), "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
		"accuracy": float(accuracy_score(y_true, y_pred)),
		"f1_per_class": dict(zip(present, map(float, f1_score(y_true, y_pred, labels=present, average=None, zero_division=0)))),
		"confusion": cm.astype(int).tolist(), "confusion_norm": cmn.tolist(), "labels": classes}


def fast_scores(y, p, k, eval_mask):
	"""(macro-F1 over the classes of eval_mask present in y, accuracy, F1 of each class, mask of the
	classes in the macro). y, p: int codes. For the bootstrap: much faster than metrics()."""
	cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
	tp, sup, prd = np.diag(cm), cm.sum(1), cm.sum(0)
	den = sup + prd
	f1 = np.divide(2 * tp, den, out=np.zeros(k), where=den > 0)
	pres = (sup > 0) & eval_mask
	return (float(f1[pres].mean()) if pres.any() else np.nan), float(tp.sum() / max(len(y), 1)), f1, pres


def fmt_cm(m, decimals=2):
	"""Markdown table of the row-normalised confusion of metrics()."""
	labels, cmn, cm = m["labels"], np.array(m["confusion_norm"]), np.array(m["confusion"])
	keep = [i for i in range(len(labels)) if cm[i].sum() > 0]
	head = "| true \\ pred | " + " | ".join(labels) + " | n |"
	L = [head, "|" + "---|" * (len(labels) + 2)]
	for i in keep:
		cells = []
		for j in range(len(labels)):
			v = cmn[i, j]
			s = ("%.*f" % (decimals, v)) if v > 0 else "."
			cells.append("**%s**" % s if i == j else s)
		L.append("| %s | %s | %d |" % (labels[i], " | ".join(cells), cm[i].sum()))
	return "\n".join(L)


# ---------------------------------------------------------------- site bootstrap
def site_bootstrap(stat, groups, n_boot, rng):
	"""Resample whole sites with replacement. stat(rows) -> {key: value} on the row positions of a
	resample; differences between models are paired if stat scores them all on the same rows.
	Returns ({key: array of n_boot values}, number of sites). The models are not refitted."""
	uniq, inv = np.unique(groups, return_inverse=True)
	order = np.argsort(inv, kind="stable")
	bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
	rows_by_site = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
	res = collections.defaultdict(list)
	for _ in range(n_boot):
		pick = rng.integers(0, len(uniq), len(uniq))
		for key, v in stat(np.concatenate([rows_by_site[i] for i in pick])).items():
			res[key].append(v)
	return {key: np.array(v) for key, v in res.items()}, len(uniq)


def ci(v):
	"""95% percentile interval, NaN resamples dropped."""
	v = v[~np.isnan(v)]
	return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
