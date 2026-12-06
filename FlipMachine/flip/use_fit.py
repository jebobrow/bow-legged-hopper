"""Install a saved fit: python use_fit.py exact_motor | adaptive
Copies fits/NAME/{seqmapsC.json, seqmapsC_hop.json, seq_nominalC.json} here and its cm_placement_params.json
(which holds the landing-catch model) to ../config/.  Save a new fit the other way round with --save NAME."""
import sys, os, shutil
here = os.path.dirname(os.path.abspath(__file__)); cfg = os.path.join(here, "..", "config")
FILES = ["seqmapsC.json", "seqmapsC_hop.json", "seq_nominalC.json"]
if len(sys.argv) > 2 and sys.argv[1] == "--save":
    d = os.path.join(here, "fits", sys.argv[2]); os.makedirs(d, exist_ok=True)
    for f in FILES: shutil.copy(os.path.join(here, f), d)
    shutil.copy(os.path.join(cfg, "cm_placement_params.json"), d); print("saved to", d)
else:
    d = os.path.join(here, "fits", sys.argv[1] if len(sys.argv) > 1 else "exact_motor")
    for f in FILES: shutil.copy(os.path.join(d, f), here)
    shutil.copy(os.path.join(d, "cm_placement_params.json"), cfg); print("installed", d)
