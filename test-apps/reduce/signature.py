#!/usr/bin/env python3
"""Observable signature of a v2 run, see ../v2common/signature.py."""
import json, os, sys
APP_DIR = os.path.dirname(os.path.realpath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(APP_DIR, "..", "v2common"))
from signature import signature

print(json.dumps(signature(APP_DIR)))
