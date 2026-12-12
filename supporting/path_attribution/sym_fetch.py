import argparse,hashlib,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from fetch import DEST,ROOT
def run(h,stage,part,wait):
    host,work=DEST[h];rel='symmetric/'+stage+'/'+h
    def ssh(cmd):return subprocess.run(['ssh','-o','ConnectTimeout=10',host,'cd '+work+' && '+cmd],capture_output=True)
    for t in range(1+wait//5):
        if ssh('test -f '+rel+'/DONE').returncode==0:break
        if t==wait//5:raise RuntimeError('job unavailable '+rel)
        time.sleep(5)
    if stage=='dev':files=[rel]
    elif part=='public':
        v=ssh(f'sha256sum {rel}/private/key.json symmetric/forecast/seal.json > {rel}/commitments.txt')
        assert v.returncode==0
        files=[rel+'/'+k for k in ['registry.json','public','time.jsonl','commitments.txt','DONE']]
    else:
        assert (ROOT/'symmetric/decisions/seal.json').is_file()
        subprocess.run(['scp',str(ROOT/'symmetric/decisions/seal.json'),host+':'+work+'/symmetric/test/decision_seal.json'],check=True)
        files=[rel+'/'+k for k in ['register','weights','private']]
    with subprocess.Popen(['ssh',host,'cd '+work+' && tar -cf - '+' '.join(files)],stdout=subprocess.PIPE) as s:
        r=subprocess.run(['tar','-xf','-'],stdin=s.stdout,cwd=ROOT);assert r.returncode==0 and s.wait()==0
    if stage=='test' and part=='private':
        for l in (ROOT/rel/'commitments.txt').read_text().splitlines():
            val,f=l.split();assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==val
    print('received',rel,part,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['dev','test']);p.add_argument('part',choices=['public','private']);p.add_argument('--wait',type=int,default=1200);a=p.parse_args()
    with ThreadPoolExecutor(2) as workers:
        for f in [workers.submit(run,h,a.stage,a.part,a.wait) for h in DEST]:f.result()
