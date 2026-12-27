# Data roots of the ml/ scripts, in one place.
#
# Without THESIS_DATA every root is where it has always been, inside the repo. With THESIS_DATA
# set (a directory, e.g. outside OneDrive on Windows) the data roots move below it, with the
# same relative layout as the repo:
#
#   DATA        <base>/ml/data                  datasets (stage1_*.parquet, .json)
#   REPORTS     <base>/ml/blackwell/reports     json, oof_*.parquet, split/ of the Blackwell scripts
#   LOGS        <base>/logs                     campaign logs (liveness, profiles, coverage_inputs, runs.csv)
#   APPS_DATA   <base>/test-apps                git-ignored outputs of the workloads (golden_alloc.json)
#   THESIS_OUT  <base>/thesis_out               default output of thesis_figures.py (and its SHAP cache)
#
# <base> is the repo root without THESIS_DATA. Not moved: REPORTS_MD, the tracked markdown
# reports, always ml/blackwell/reports/ of the repo, so that git diff still checks them.
# Scripts/ helpers (liveness_report, ...) are code, imported from the repo.
#
#   python ml/paths.py      prints the roots and whether they exist

import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML = os.path.join(REPO, "ml")
BASE = os.path.abspath(os.path.expanduser(os.environ["THESIS_DATA"])) if os.environ.get("THESIS_DATA") else REPO


def _root(rel):
	return os.path.join(BASE, *rel.split("/"))


DATA = _root("ml/data")
REPORTS = _root("ml/blackwell/reports")
LOGS = _root("logs")
APPS_DATA = _root("test-apps")
THESIS_OUT = _root("thesis_out")
REPORTS_MD = os.path.join(ML, "blackwell", "reports")


def data(*p):
	return os.path.join(DATA, *p)


def reports(*p):
	return os.path.join(REPORTS, *p)


def logs(*p):
	return os.path.join(LOGS, *p)


def apps_data(*p):
	return os.path.join(APPS_DATA, *p)


def rel(path):
	"""Path as the outputs record it: relative to BASE if below it, else to the repo, with '/'.
	Without THESIS_DATA this is os.path.relpath(path, REPO), as the scripts wrote before."""
	path = os.path.abspath(path)
	for b in (BASE, REPO):
		try:
			inside = os.path.commonpath([path, b]) == b
		except ValueError:  # Windows: different drives
			inside = False
		if inside:
			return os.path.relpath(path, b).replace(os.sep, "/")
	return path.replace(os.sep, "/")


if __name__ == "__main__":
	print("THESIS_DATA =", os.environ.get("THESIS_DATA") or "(not set: repo)")
	for k in ("REPO", "DATA", "REPORTS", "LOGS", "APPS_DATA", "THESIS_OUT", "REPORTS_MD"):
		v = globals()[k]
		print("%-10s %s %s" % (k, "ok     " if os.path.isdir(v) else "MISSING", v))
