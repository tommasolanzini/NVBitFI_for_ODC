# Report of ml/blackwell/train_mlp_v2.py: ml/blackwell/reports/mlp-v1-<date>.md and the json with all its
# numbers (paths.REPORTS). It uses whatever is already done and lists what is missing.
#
#   python ml/blackwell/train_mlp_v2.py report <date>

import json, os, platform, re
import numpy as np
import pandas as pd

import cv
import paths as P
import train_mlp_v2 as M

SUB = {"sdc": "SDC", "crash": "crash + timeout"}
FW = {"fw": "con fw_", "nofw": "senza fw_"}


def f3(x):
	return "–" if x is None or x != x else "%.3f" % x


def d3(d, ci):
	return "%+.3f [%+.3f, %+.3f]" % (d, *ci)


def table(head, rows):
	return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def verdict(ci, up="meglio", down="peggio"):
	return up if ci[0] > 0 else down if ci[1] < 0 else "differenza non distinguibile da zero"


def versions():
	import lightgbm, matplotlib, scipy, sklearn, torch
	return {"python": platform.python_version(), "torch": torch.__version__, "matplotlib": matplotlib.__version__, "lightgbm": lightgbm.__version__,
		"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__}


def ref_check():
	"""gbdt_uni_fw against the stored OOF of train_v2.py."""
	p = M.oof_path("gbdt_uni_fw")
	if not os.path.isfile(p):
		return None
	a, b = pd.read_parquet(p), pd.read_parquet(P.reports(M.REF_OOF))
	c = [x for x in b if x.startswith("p_")]
	return {"max_dp": float(np.abs(a[c].to_numpy() - b[c].to_numpy()).max()), "same_folds": bool((a.fold == b.fold).all()), "rows": len(a)}


def synthesis(E):
	"""Five lines, from the numbers with fw_."""
	R = E.get("fw")
	if not R or "gbdt_uni" not in R["models"] or "mlp" not in R["select"]["best"]:
		return ["Sintesi non disponibile: mancano la GBDT di riferimento o le MLP con fw_ (vedi \"Cosa non è andato\")."]
	mm, best = R["models"], R["select"]["best"]
	b = best["mlp"]
	L = []
	parts = []
	for s in M.SUBSETS:
		x = mm[b][s]["vs_gbdt_uni"]["macro_f1"]
		parts.append("%s %s contro %s, Δ %s: %s" % (SUB[s], f3(mm[b][s]["macro_f1"]), f3(mm["gbdt_uni"][s]["macro_f1"]), d3(x["d"], x["ci"]), verdict(x["ci"])))
	L.append("**La MLP pareggia la GBDT?** MLP scelta sui siti tenuti da parte: %s. Macro-F1: %s." % (M.NAMES[b], "; ".join(parts)))
	u = best["mlp_uni"]
	if u != b:
		L[-1] += " Tra le uniche, %s: %s." % (M.NAMES[u], "; ".join("%s Δ %s: %s" % (SUB[s], d3(x["d"], x["ci"]), verdict(x["ci"]))
			for s in M.SUBSETS for x in [mm[u][s]["vs_gbdt_uni"]["macro_f1"]]))
	parts = []
	if "gbdt_sep" in mm:
		for s in M.SUBSETS:
			x = mm["gbdt_sep"][s]["vs_gbdt_uni"]["macro_f1"]
			parts.append("GBDT %s %s (%s)" % (SUB[s], d3(x["d"], x["ci"]), verdict(x["ci"])))
	for a in "AB":
		if "mlp_uni_" + a in mm and "mlp_sep_" + a in mm:
			parts.append("MLP %s: SDC %+.3f, crash %+.3f" % (a, *(mm["mlp_sep_" + a][s]["macro_f1"] - mm["mlp_uni_" + a][s]["macro_f1"] for s in M.SUBSETS)))
	L.append("**Serve separare SDC e crash?** Δ macro-F1, separata − unica: %s." % "; ".join(parts))
	parts = []
	for s in M.SUBSETS:
		g, m = mm["gbdt_uni"][s], mm[b][s]
		x, y = m["vs_gbdt_uni"]["ece"], m["vs_gbdt_uni"]["ece_cal"]
		parts.append("%s ECE prima %s contro %s (%s), dopo %s contro %s (%s)" % (SUB[s], f3(m["ece"]), f3(g["ece"]), verdict(x["ci"], "peggio", "meglio"),
			f3(m["ece_cal"]), f3(g["ece_cal"]), verdict(y["ci"], "peggio", "meglio")))
	L.append("**È meglio calibrata?** MLP contro GBDT, prima e dopo il temperature scaling: %s." % "; ".join(parts))
	if "avg" in mm:
		res = []
		for a in [a for a in M.AVGS if a in mm]:
			parts = []
			for s in M.SUBSETS:
				v = mm[a][s]["vs_gbdt_uni"]
				parts.append("%s Δ macro-F1 %s: %s, Δ accuracy %s" % (SUB[s], d3(v["macro_f1"]["d"], v["macro_f1"]["ci"]), verdict(v["macro_f1"]["ci"]),
					d3(v["accuracy"]["d"], v["accuracy"]["ci"])))
			res.append("%s%s, contro la GBDT unica: %s." % ("" if a == "avg" else "Aggiunta dopo aver visto i risultati: ",
				" + ".join(M.NAMES[x] for x in E["avg_members"][a + "_fw"]), "; ".join(parts)))
		L.append("**La media GBDT+MLP aiuta?** " + " ".join(res))
	else:
		L.append("**La media GBDT+MLP aiuta?** Non calcolata.")
	q = R["quant"]
	if q.get("gbdt_uni") and q.get(b):
		parts = []
		for m in [b] + M.AVGS:
			if q.get(m):
				parts.append("%s: " % M.NAMES[m] + "; ".join("%s %s contro %s, Δ %s" % (SUB[s], f3(q[m][s]["fine"]["tv"]), f3(q["gbdt_uni"][s]["fine"]["tv"]),
					d3(q[m][s]["fine"]["d_tv"], q[m][s]["fine"]["d_ci"])) for s in M.SUBSETS))
		L.append("**E la quantificazione EM?** TV fine (più bassa è meglio) contro la GBDT unica. %s." % ". ".join(parts))
	else:
		L.append("**E la quantificazione EM?** Non disponibile.")
	return L


def section(fs, R):
	md = ["## Risultati %s\n" % FW[fs]]
	ms = list(R["models"])
	for s in M.SUBSETS:
		x0 = R["models"][ms[0]][s]
		md.append("### %s: classificazione (%d righe, %d siti)\n" % (SUB[s], x0["n"], x0["sites"]))
		rows = []
		for m in ms:
			e = R["models"][m][s]
			v = e.get("vs_gbdt_uni")
			rows.append([M.NAMES[m], "%s [%s, %s]" % (f3(e["macro_f1"]), *map(f3, e["macro_f1_ci"])), d3(v["macro_f1"]["d"], v["macro_f1"]["ci"]) if v else "rif.",
				f3(e["accuracy"]), d3(v["accuracy"]["d"], v["accuracy"]["ci"]) if v else "rif."])
		md.append(table(["modello", "macro-F1 [IC 95%]", "Δ macro-F1 contro GBDT unica", "accuracy", "Δ accuracy contro GBDT unica"], rows))
		if "gbdt_sep" in ms:
			rows = [[M.NAMES[m]] + [d3(R["models"][m][s]["vs_gbdt_sep"][n]["d"], R["models"][m][s]["vs_gbdt_sep"][n]["ci"]) for n in ("macro_f1", "accuracy")]
				for m in ms if "_sep_" in m]
			if rows:
				md.append("MLP separata contro GBDT separata (stessa separazione, cambia solo il modello):\n")
				md.append(table(["modello", "Δ macro-F1", "Δ accuracy"], rows))
		md.append("F1 per classe; tra parentesi quadre l'IC 95% della differenza contro la GBDT unica, in grassetto se non contiene lo zero:\n")
		cl = sorted({c for m in ms for c in R["models"][m][s]["f1"]})
		n = M.data()["tr"].label[M.data()["masks"][s]].value_counts()
		rows = []
		for c in cl:
			r = ["%s (%d)" % (c, n[c])]
			for m in ms:
				e = R["models"][m][s]
				t = f3(e["f1"].get(c))
				if "vs_gbdt_uni" in e:
					lo, hi = e["vs_gbdt_uni"]["f1"][c]["ci"]
					t = "%s [%+.2f, %+.2f]" % (t, lo, hi)
					t = "**%s**" % t if lo > 0 or hi < 0 else t
				r.append(t)
			rows.append(r)
		md.append(table(["classe (righe)"] + [M.NAMES[m] for m in ms], rows))
		md.append("### %s: calibrazione\n" % SUB[s])
		rows = []
		for m in ms:
			e = R["models"][m][s]
			T = R["models"][m]["T"]
			T = T.get(s, T.get("all"))
			v = e.get("vs_gbdt_uni")
			rows.append([M.NAMES[m], f3(e["ece"]), f3(e["ece_cal"]), d3(v["ece_cal"]["d"], v["ece_cal"]["ci"]) if v else "rif.", f3(e["nll"]), f3(e["nll_cal"]),
				"%.2f–%.2f" % (min(T), max(T))])
		md.append(table(["modello", "ECE prima", "ECE dopo", "Δ ECE dopo, contro GBDT unica", "log-loss prima", "log-loss dopo", "T (min–max sui fold)"], rows))
	S = R["select"]
	md.append("### Scelta sui siti tenuti da parte\n")
	rows = [[M.NAMES[m]] + [f3(float(np.mean(S["loss"][m][s]))) for s in M.SUBSETS] + [f3(S["score"][m])] for m in S["loss"]]
	md.append(table(["modello", "loss SDC", "loss crash", "media (criterio)"], rows))
	names = {"mlp": "MLP", "gbdt": "GBDT", "mlp_uni": "MLP unica, A o B", "mlp_sep": "MLP separata, A o B"}
	md.append("Scelti: " + "; ".join("%s → %s (vincitori fold per fold: %s)" % (names[f], M.NAMES[m], ", ".join(M.NAMES[x] for x in S["per_fold"][f])) for f, m in S["best"].items()) + ".\n")
	if "nested_mlp" in R:
		b = S["best"]["mlp"]
		md.append("Controllo: scegliendo la MLP separatamente in ogni fold, solo sui suoi siti tenuti da parte, macro-F1 %s (con la scelta unica: %s).\n" % (
			", ".join("%s %s" % (SUB[s], f3(R["nested_mlp"][s]["macro_f1"])) for s in M.SUBSETS), ", ".join("%s %s" % (SUB[s], f3(R["models"][b][s]["macro_f1"])) for s in M.SUBSETS)))
	q = {m: v for m, v in R["quant"].items() if v}
	md.append("### Quantificazione EM\n")
	if not q:
		md.append("Non disponibile.\n")
	for s in M.SUBSETS if q else ():
		rows = []
		for m, v in q.items():
			r = [M.NAMES[m]]
			for n in M.LEVELS:
				e = v[s][n]
				r += [f3(e["tv"]) + (" (%s)" % d3(e["d_tv"], e["d_ci"]) if m != "gbdt_uni" and "d_tv" in e else ""), "%.2f / %s" % (e["coverage"], f3(e["width"]))]
			rows.append(r)
		md.append("%s, media su %d celle (workload):\n" % (SUB[s], next(iter(q.values()))[s]["cells"]))
		md.append(table(["modello", "TV fine (Δ)", "copertura / larghezza", "TV gruppi iniettore (Δ)", "copertura / larghezza", "TV gruppi mitigazione (Δ)", "copertura / larghezza"], rows))
	return md


def problems(E):
	md = ["## Cosa non è andato\n"]
	errs = []
	if os.path.isfile(M.out("errors.jsonl")):
		with open(M.out("errors.jsonl"), encoding="utf-8") as f:
			errs = [json.loads(l) for l in f if l.strip()]
	md.append("Errori registrati: %s\n" % ("nessuno." if not errs else ""))
	md += ["- %s, %s: `%s`" % (e["when"], e["what"], e["error"]) for e in errs] + ([""] if errs else [])
	miss = [("addestramento ", m, fs) for fs in M.FEATS for m in M.MODELS + M.AVGS if not os.path.isfile(M.out("%s_%s.json" % (m, fs)))]
	miss += [("quantificazione ", m, fs) for fs in M.FEATS for m in M.MODELS + M.AVGS if not os.path.isfile(M.out("quant_%s_%s.json" % (m, fs)))]
	md.append("Configurazioni mancanti: %s\n" % ("nessuna." if not miss else "; ".join("%s%s %s" % (a, M.NAMES[m], FW[fs]) for a, m, fs in miss) + "."))
	md.append("Tempi (secondi):\n")
	rows = []
	est = M.jread(M.out("estimate.json")) if os.path.isfile(M.out("estimate.json")) else {"seconds_per_config": {}}
	for m in M.MODELS + M.AVGS:
		r = [M.NAMES[m], "%.0f" % est["seconds_per_config"][m] if m in est["seconds_per_config"] else "–"]
		for fs in M.FEATS:
			for p in ("%s_%s.json", "quant_%s_%s.json"):
				p = M.out(p % (m, fs))
				r.append("%.0f" % M.jread(p)["seconds"] if os.path.isfile(p) else "–")
		rows.append(r)
	md.append(table(["modello", "stima per addestramento", "addestramento con fw_", "quantificazione con fw_", "addestramento senza fw_", "quantificazione senza fw_"], rows))
	return md


def write(date):
	"""The text between the NOTE marks of an existing report is hand-written and kept."""
	E = {"date": date, "versions": versions(), "ref_check": ref_check(), "quant_check": M.quant_check(), "avg_members": {}}
	for fs in M.FEATS:
		if M.available(fs, avg=False):
			E[fs] = M.evaluate(fs)
		for a in M.AVGS:
			if os.path.isfile(M.out("%s_%s.json" % (a, fs))):
				E["avg_members"]["%s_%s" % (a, fs)] = M.jread(M.out("%s_%s.json" % (a, fs)))["members"]
	path = os.path.join(P.REPORTS_MD, "mlp-v1-%s.md" % date)
	old = open(path, encoding="utf-8").read() if os.path.isfile(path) else ""
	keep = re.search(r"<!-- NOTE -->\n(.*?)<!-- /NOTE -->\n", old, re.S)
	D = M.data()
	md = ["# MLP contro GBDT sul v2 finale (%s)\n" % date, "## Sintesi\n"]
	md += ["%d. %s" % (i + 1, l) for i, l in enumerate(synthesis(E))] + [""]
	md.append("Δ con IC 95%, risultati con fw_. \"Non distinguibile da zero\" non vuol dire uguale: la larghezza dell'IC dice quanto può valere la differenza.\n")
	md.append("## Metodo\n")
	md.append("- Dati: `stage1_v2_final.parquet`, %d righe, %d classi, feature A+xid+v2 (%d con fw_, %d senza). Fold esterni e siti tenuti da parte di `ml/cv.py`, uguali per tutti i modelli; i modelli separati usano gli stessi fold, ristretti alle proprie righe." % (
		len(D["tr"]), len(D["classes"]), len(D["feats"]["fw"]), len(D["feats"]["nofw"])))
	md.append("- *Unica*: un modello per tutte le righe, con l'esito tra le feature. *Separata*: un modello per gli SDC e uno per crash + timeout, con pesi di classe calcolati dentro il sottoinsieme.")
	md.append("- MLP (`ml/mlp.py`): A = 128-64, B = 128-64-32, ReLU, dropout 0.2, Adam lr 1e-3, weight decay 1e-4, batch 256, massimo 200 epoch, patience 10, media di 5 seed.")
	md.append("- Preprocessing calcolato solo sulle righe di fit (né siti tenuti da parte né test): numeriche standardizzate sui valori presenti e tagliate a ±5, colonne 0/1 invariate, mancanti → 0 (dopo la standardizzazione, cioè la media) più un indicatore per ogni feature con mancanti.")
	md.append("- Scelta di architettura e configurazione: cross-entropy pesata sui siti tenuti da parte, media di SDC e crash, media sui fold. I siti tenuti da parte di un fold stanno nel test di un altro: per questo c'è anche il controllo con la scelta fold per fold.")
	md.append("- IC: bootstrap per sito, %d ricampionamenti, appaiato tra i modelli, senza riaddestrare. ECE: classe più probabile, 15 intervalli di uguale larghezza. T: uno per modello addestrato, stimato con la log-loss non pesata sui siti tenuti da parte." % M.N_BOOT)
	md.append("- Media GBDT+MLP: media delle probabilità non calibrate della GBDT e della MLP con la loss più bassa sui siti tenuti da parte (%s). *Media delle uniche (post-hoc)*: GBDT unica e MLP unica con la loss più bassa (%s); aggiunta dopo aver visto i risultati della griglia, quindi esplorativa." % tuple(
		", ".join("%s: %s" % (FW[fs], " + ".join(M.NAMES[x] for x in E["avg_members"][a + "_" + fs])) for fs in M.FEATS if a + "_" + fs in E["avg_members"]) or "non calcolata" for a in M.AVGS))
	md.append("- Quantificazione: protocollo del report finale v2 (siti separati, pesi liveness per sito, massimo 150 run di calibrazione per classe), sulle probabilità OOF non scalate (EM ha già il suo calibratore). Stesse campagne simulate per ogni modello; il Δ della TV è appaiato e il suo intervallo è il 95% delle 200 campagne: non include l'incertezza dovuta ai siti o all'addestramento.")
	md.append("- Versioni: " + ", ".join("%s %s" % x for x in E["versions"].items()) + ".\n")
	md.append("## Verifiche\n")
	r, q = E["ref_check"], E["quant_check"]
	if r:
		md.append("- GBDT unica rifatta con questo script contro `%s`: differenza massima delle probabilità %.1e su %d righe, fold uguali: %s." % (M.REF_OOF, r["max_dp"], r["rows"], "sì" if r["same_folds"] else "NO"))
	if q:
		md.append("- Quantificazione della GBDT unica contro `%s`, %d celle: differenza massima TV fine %.1e, TV gruppi mitigazione %.1e, copertura %.1e, larghezza %.1e." % (
			M.REF_QUANT, q["cells"], q["max_tv"], q["max_mitigation"], q["max_coverage"], q["max_width"]))
	md.append("")
	for fs in M.FEATS:
		if fs in E:
			md += section(fs, E[fs])
	md += problems(E)
	md.append("<!-- NOTE -->\n%s<!-- /NOTE -->\n" % (keep.group(1) if keep else ""))
	md.append("## Riprodurre\n\n```\npython ml/blackwell/train_mlp_v2.py all %s      # salta le configurazioni già finite\npython ml/blackwell/train_mlp_v2.py report %s   # solo il report\n```\n" % (date, date))
	md.append("Sotto `THESIS_DATA`, in `ml/blackwell/reports/`: `mlp-v1-%s.json` (tutti i numeri), `oof_v2-final_mlp-v1_*.parquet` (formato di `train_v2.py`) e `mlp-v1/` (embedding OOF `emb_*.npy` con forma righe × seed × dimensione, reti `models_*.pt`, siti tenuti da parte, quantificazione, log)." % date)
	M.jwrite(E, P.reports("mlp-v1-%s.json" % date))
	with open(path, "w", encoding="utf-8") as f:
		f.write("\n".join(md) + "\n")
	print("->", path)
