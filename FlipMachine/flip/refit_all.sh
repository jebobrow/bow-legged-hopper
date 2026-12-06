# Refit everything the flip controller learns, for the robot/motor now in config/ (about 1.5 h on 4 cores).
# Run from this folder (Git Bash / WSL on Windows, or translate the lines to a .bat).  MOTOR_VAR=0.15 trains the
# motor-adaptive fit (random +-15% torque/speed in every run); MOTOR_VAR=0 fits the exact motor in MOTOR_CURVE.
set -e
export MOTOR_VAR=${MOTOR_VAR:-0}
python -c "
import json, os
os.environ['MOTOR_VAR']='0'
from seq import run, set_motor
set_motor()
r=run(T_after=0.0); print('nominal flip', r['fail'], r.get('flip_deg'))
O=json.load(open('seq_nominalC.json'))['target']
T={'D0':r['lo1'][:4].tolist(),'D1':r['lo2'][:4].tolist(),'D2':[355.0],'D3':(r['lo3'][:4].tolist() if 'lo3' in r else O['D3']),'D4':(r['lo4'][:4].tolist() if 'lo4' in r else O['D4'])}
json.dump({'target':T},open('seq_nominalC.json','w')); print(T)"
echo "== flip maps from set starts"; python seqfit.py 1000 | tail -3
python -c "
import pickle,json,numpy as np
from seqctl import fit
R=pickle.load(open('seqfit_rowsC.pkl','rb')); M=fit(R); json.dump(M,open('seqmapsC.json','w'))
for k,v in M.items(): print(k,v['n'],np.round(v['rms'],4))"
echo "== closed-loop refinement"; python seqfit2.py 500 0.5 1 | tail -6; python seqfit2.py 500 0.5 2 | tail -6; python seqfit2.py 500 0.4 3 | tail -6
cp seqmapsC.json seqmapsC_before_hop.json; cp seqfit_rowsC.pkl seqfit_rowsC_before_hop.pkl
echo "== starts from hopping"; python seqfit_hop.py 400 | tail -6; cp seqmapsC.json seqmapsC_hop.json; cp seqmapsC_before_hop.json seqmapsC.json
echo "== landing catch"; SEED0=0 PRE_P=0.3 python catchfit.py 400 3 | tail -3; python catchmap2.py ../config/cm_placement_params.json
SEED0=9000 PRE_P=0.5 ONPOLICY=1 APPEND=1 python catchfit.py 400 3 | tail -3; python catchmap2.py ../config/cm_placement_params.json
echo "== test"; python evalM.py
