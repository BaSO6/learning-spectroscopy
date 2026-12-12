import hashlib
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from protocol import ROOT, DATA

def create():
    destination=ROOT/'ouro_online_rl_blind.zip'
    papers=['PROTOCOL.md','REPORT.md','launch.sh','workflow.sh','environment.txt','summary.json',
            'trajectory_metrics.csv','heldout_credit.csv','recovered_laws.csv','autonomous_trajectory.pdf','credit_recovery.pdf']
    paths=[*ROOT.glob('*.py'),*[ROOT/n for n in papers],ROOT.parent/'runtime.py',ROOT.parent/'setup_arms.py',
           *sorted(p for p in DATA.rglob('*') if p.is_file() and 'endpoints' not in p.relative_to(DATA).parts)]
    checks={}
    for p in paths:
        name=str(p.relative_to(ROOT.parent))
        checks[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths:
            z.write(p,str(p.relative_to(ROOT.parent)))
        z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sorted(checks.items())))
    with ZipFile(destination) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in checks.items())
    print(destination.name,destination.stat().st_size,'bytes;',len(paths),'files plus manifest')
if __name__=='__main__':create()
