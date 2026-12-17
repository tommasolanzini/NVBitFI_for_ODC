#!/usr/bin/env python3
# Stage-1 GBDT on the v2 pilot dataset (ml/blackwell/build_dataset_v2.py), with the folds, seed and
# parameters of ml/blackwell/train_gbdt.py and the reference variants of 2026-11-25:
#
#   A+xid      v1 features (f_, no f_v2_) + workload one-hot
#   B2+xid     v1 features without B2_DROP and without the workload one-hot
#   A+xid+v2   A+xid plus the new signatures (f_v2_*)
#   B2+xid+v2  B2+xid plus the new signatures
#
# The first two isolate the effect of the workloads, the last two add the signatures.
#
#   ~/thesis/venv-ml/bin/python ml/blackwell/train_v2.py [date] -> ml/blackwell/reports/train-v2-<date>.json,
#       ml/blackwell/reports/oof_v2_<variant>.parquet (A+xid and A+xid+v2: input of the quantification)

import datetime, json, os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)  # ml/
sys.path.insert(0, HERE)
import train_gbdt as T  # noqa: E402

DATA = os.environ.get("STAGE1_V2", os.path.join(ML, "data/stage1_v2.parquet"))
TAG = os.environ.get("V2_TAG", "") # suffix of the outputs, e.g. "-full" for the full campaign
MIN_ROWS = 10 # a class enters training with at least this many visible rows and 2 sites
OOF_VARIANTS = ("A+xid", "A+xid+v2", "A+xid+v2+cd")


def main():
	date = sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().isoformat()
	full = pd.read_parquet(DATA)
	cnt, sites = full.label.value_counts(), full.groupby("label").meta_site.nunique()
	keep = [c for c in cnt.index if cnt[c] >= MIN_ROWS and sites[c] >= 2]
	tr = full[full.label.isin(keep)].reset_index(drop=True)
	classes = sorted(keep)
	k = len(classes)
	y = tr.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
	groups = tr.meta_site.to_numpy()
	v1f = [c for c in tr.columns if c.startswith("f_") and not c.startswith(("f_v2_", "f_cd_"))]
	cdf = [c for c in tr.columns if c.startswith("f_cd_")] # coredump (S11), when the campaign has it
	v2f = [c for c in tr.columns if c.startswith("f_v2_")]
	fw = [c for c in tr.columns if c.startswith("fw_")]
	b2 = [c for c in v1f if c not in T.B2_DROP]
	feats = {"A+xid": v1f + fw, "B2+xid": b2, "A+xid+v2": v1f + fw + v2f, "B2+xid+v2": b2 + v2f}
	if cdf:
		feats.update({"A+xid+v2+cd": v1f + fw + v2f + cdf, "B2+xid+v2+cd": b2 + v2f + cdf})
	splits = list(StratifiedGroupKFold(n_splits=T.N_FOLDS, shuffle=True, random_state=T.SEED).split(tr, y, groups))
	R = {"date": date, "rows": len(tr), "dropped_classes": {c: int(cnt[c]) for c in cnt.index if c not in keep},
		"classes": classes, "rows_per_class": {c: int(cnt[c]) for c in classes}, "sites_per_class": {c: int(sites[c]) for c in classes},
		"rows_by_outcome_class": {"%s|%s" % (o, c): int(n) for (o, c), n in tr.groupby(["meta_outcome_class_for_rates", "label"]).size().items()},
		"features": feats, "variants": {}}
	cm = (tr.f_out_sdc == 0).to_numpy()
	for v, fs in feats.items():
		p, fold, it = T.cross_val(tr, fs, classes, splits, groups)
		pred = np.array(classes)[p.argmax(1)]
		res = {"iters": it, "subsets": T.by_subset(tr, pred, classes)}
		res["pairs_crash"] = T.confused_pairs(res["subsets"]["crash_timeout"])
		res["pairs_sdc"] = T.confused_pairs(res["subsets"]["sdc"])
		res["per_workload"] = {w: {s: T.metrics(tr.label[m & (tr.meta_workload == w).to_numpy()].to_numpy(), pred[m & (tr.meta_workload == w).to_numpy()], classes)["macro_f1"]
			for s, m in (("sdc", ~cm), ("crash", cm))} for w in sorted(tr.meta_workload.unique())}
		if v in OOF_VARIANTS:
			oof = tr[[c for c in tr.columns if c.startswith("meta_")] + ["label", "f_out_sdc"]].copy()
			oof["fold"] = fold
			for i, c in enumerate(classes):
				oof["p_" + c] = p[:, i]
			oof.to_parquet(os.path.join(T.REPORTS, "oof_v2%s_%s.parquet" % (TAG, v.replace("+", "_"))), index=False)
		R["variants"][v] = res
		print(v, {s: round(m["macro_f1"], 3) for s, m in res["subsets"].items()}, flush=True)
	# SHAP of the final model with the most features, SDC and crash rows separately
	top = "A+xid+v2+cd" if cdf else "A+xid+v2"
	R["shap_variant"] = top
	fs = feats[top]
	rounds = int(np.median(R["variants"][top]["iters"]))
	m = T.fit_rounds(tr[fs], y, k, rounds)
	R["shap"] = {}
	for name, mask in (("sdc", ~cm), ("crash", cm)):
		sub = tr[mask].reset_index(drop=True)
		if len(sub):
			R["shap"][name] = T.shap_importance(m, sub[fs], classes)
	json.dump(R, open(os.path.join(T.REPORTS, "train-v2%s-%s.json" % (TAG, date)), "w"), indent=1, default=str)


if __name__ == "__main__":
	main()
