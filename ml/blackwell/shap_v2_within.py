#!/usr/bin/env python3
# SHAP of the v2 signatures INSIDE each outcome subset (final analysis, 2026-12-03). No GPU.
#
#   ~/thesis/venv-ml/bin/python ml/blackwell/shap_v2_within.py <stage1.parquet> <train-v2 json> <out.json>
#
# train_v2.py reports mean |SHAP| per subset. On the crash rows most v2 signatures are missing
# (the process dies before the output exists), so their SHAP there is nearly the same on every
# crash row: it says "this is a crash row", not which class. The subset is known before stage 1
# (f_out_sdc), so what matters is the part that changes inside the subset:
#   within = mean over rows and classes of |phi - mean_subset(phi)|   (centred SHAP)
# next to the plain mean |phi|. Same model as train_v2.py: classes kept with >= MIN_ROWS rows
# and 2 sites, A+xid+v2 features, median iterations of the folds, all rows, balanced weights.

import json, os, sys
import numpy as np
import pandas as pd
import shap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_gbdt as T  # noqa: E402


def main():
	data, tj, out = sys.argv[1:4]
	full = pd.read_parquet(data)
	R = json.load(open(tj, encoding="utf-8"))
	classes = R["classes"]
	tr = full[full.label.isin(classes)].reset_index(drop=True)
	y = tr.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
	fs = R["features"]["A+xid+v2"]
	rounds = int(np.median(R["variants"]["A+xid+v2"]["iters"]))
	m = T.fit_rounds(tr[fs], y, len(classes), rounds)
	rng = np.random.default_rng(T.SEED)
	res = {"data": data, "rounds": rounds, "classes": classes, "subsets": {}}
	for name, mask in (("sdc", tr.f_out_sdc == 1), ("crash", tr.f_out_sdc == 0)):
		sub = tr[mask.to_numpy()].reset_index(drop=True)
		idx = rng.choice(len(sub), min(T.SHAP_ROWS, len(sub)), replace=False)
		sv = shap.TreeExplainer(m).shap_values(sub[fs].iloc[idx])
		sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv) # (rows, features, classes)
		plain = np.abs(sv).mean(0).sum(1)
		within = np.abs(sv - sv.mean(0, keepdims=True)).mean(0).sum(1)
		lab = sub.label.iloc[idx].to_numpy()
		per_class = {}
		for i, c in enumerate(classes): # centred SHAP of class c's output, on the rows of class c
			r = lab == c
			if r.sum() >= 10:
				w = np.abs(sv[:, :, i] - sv[:, :, i].mean(0)).mean(0)
				per_class[c] = sorted(((f, float(v)) for f, v in zip(fs, w) if f.startswith("f_v2_")), key=lambda t: -t[1])[:3]
		res["subsets"][name] = {"rows": int(len(idx)), "plain": dict(zip(fs, map(float, plain))), "within": dict(zip(fs, map(float, within))),
			"per_class_top_v2": per_class}
	json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
	print("->", out)


if __name__ == "__main__":
	main()
