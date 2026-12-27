# LightGBM model of stage 1 for ml/cv.py, plus the fit with fixed rounds and SHAP. General: no
# dependence on the GPU. Near-default hyperparameters, no tuning.

import os, sys
import numpy as np
import lightgbm as lgb
import shap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # cv
from cv import SEED, balanced_weights  # noqa: E402

PARAMS = dict(objective="multiclass", learning_rate=0.05, num_leaves=31, min_child_samples=20,
	feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, seed=SEED, deterministic=True,
	num_threads=8, verbose=-1)
MAX_ROUNDS, EARLY_STOP = 3000, 50
SHAP_ROWS = 4000


class GBDT:
	"""Model for cv.cross_val: early stopping on the weighted multiclass log-loss of the held-out sites."""

	def __init__(self, k):
		self.k = k

	def fit(self, X, y, w, X_val, y_val, w_val):
		dtr = lgb.Dataset(X, y, weight=w)
		dva = lgb.Dataset(X_val, y_val, weight=w_val, reference=dtr)
		self.booster = lgb.train(dict(PARAMS, num_class=self.k), dtr, MAX_ROUNDS, valid_sets=[dva],
			callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
		self.best_iteration = self.booster.best_iteration
		return self

	def predict_proba(self, X):
		return self.booster.predict(X, num_iteration=self.best_iteration)


def fit_rounds(X, y, k, rounds):
	"""Booster on all the rows, fixed number of rounds, no early stopping."""
	return lgb.train(dict(PARAMS, num_class=k), lgb.Dataset(X, y, weight=balanced_weights(y, k)), rounds)


def shap_importance(model, X, classes):
	rng = np.random.default_rng(SEED)
	idx = rng.choice(len(X), min(SHAP_ROWS, len(X)), replace=False)
	sv = shap.TreeExplainer(model).shap_values(X.iloc[idx])
	sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)  # (rows, features, classes)
	mean_abs = np.abs(sv).mean(0)  # (features, classes)
	feats = list(X.columns)
	glob = sorted(zip(feats, mean_abs.sum(1)), key=lambda t: -t[1])
	per = {c: sorted(zip(feats, mean_abs[:, i]), key=lambda t: -t[1])[:8] for i, c in enumerate(classes)}
	return {"global": [(f, float(v)) for f, v in glob], "per_class": {c: [(f, float(v)) for f, v in l] for c, l in per.items()}}
