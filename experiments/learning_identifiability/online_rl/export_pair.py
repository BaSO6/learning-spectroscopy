import sys, pathlib, zipfile, hashlib, json
from concurrent.futures import ThreadPoolExecutor
from time import sleep
from pathlib import Path
names=['untouched','task_only','structured']
def export(a,i):
    final=Path('exports')/f'{a}_{i}.npz'
    while not Path(f'data/scores/{a}/{i}.json').is_file():sleep(5)
    temp=final.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
        for k in ('truth','recovered'):
            z.write(Path(f'data/endpoints/{a}/{i}_{k}.npy'),k+'.npy')
    temp.replace(final)
Path('exports').mkdir(exist_ok=True)
with ThreadPoolExecutor(9) as workers:
    list(workers.map(lambda item:export(*item),[(a,i) for a in names for i in range(3)]))
