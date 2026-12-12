"""Fetch local study outputs through the explicitly configured SSH aliases."""
import argparse,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DEST={'huawei':('huawei-current','/home/ma-user/work/fish_path_v2_20261203'),'zenith':('zenith','/root/fish_path_v2_20261203')}
def fetch(host,stage,which,wait):
    alias,dest=DEST[host];rel=f'{stage}/{host}'
    if which=='public':
        cmd=f'cd {dest} && test -f {rel}/DONE && sha256sum {rel}/private/key.json forecast/seal.json > {rel}/commitments.txt'
        for attempt in range(1+wait//5):
            v=subprocess.run(['ssh','-o','ConnectTimeout=10',alias,cmd],capture_output=True)
            if v.returncode==0:break
            if attempt==wait//5:raise RuntimeError(f'{rel}: unavailable or incomplete: '+v.stderr.decode())
            time.sleep(5)
        files=['public','registry.json','commitments.txt','DONE']
        if stage=='test':files.append('time.jsonl')
    else:
        seal={'test':'decisions/seal.json','equivalent':'equivalent/seal.json','balance_control':'balance_control/seal.json'}[stage]
        assert (ROOT/seal).is_file()
        subprocess.run(['scp','-o','ConnectTimeout=10',str(ROOT/seal),f'{alias}:{dest}/{stage}/local_prediction_seal.json'],check=True)
        files=['private','weights']+(['register'] if stage=='test' else [])
    args=' '.join(f'{rel}/{s}' for s in files)
    with subprocess.Popen(['ssh','-o','ConnectTimeout=10',alias,f'cd {dest} && tar -cf - {args}'],stdout=subprocess.PIPE) as sender:
        recv=subprocess.run(['tar','-xf','-'],cwd=ROOT,stdin=sender.stdout)
        if recv.returncode or sender.wait():raise RuntimeError(f'transfer failed for {rel} {which}')
    if which=='private':
        import hashlib
        for line in (ROOT/rel/'commitments.txt').read_text().splitlines():
            val,path=line.split();assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==val
    print('received',rel,which,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['test','equivalent','balance_control']);p.add_argument('which',choices=['public','private']);p.add_argument('--wait',type=int,default=0);a=p.parse_args()
    with ThreadPoolExecutor(2) as tp:
        futures=[tp.submit(fetch,h,a.stage,a.which,a.wait) for h in DEST]
        for f in futures:f.result()
