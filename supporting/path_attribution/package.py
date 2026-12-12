from pathlib import Path
import hashlib,zipfile,base64
from html.parser import HTMLParser
from scoring import *
class Check(HTMLParser):
    def handle_starttag(self,t,attrs):
        d=dict(attrs)
        if t=='a':assert (ROOT/d['href']).is_file(),d
        if t=='img':assert base64.b64decode(d['src'].split(',')[1]).startswith(b'\x89PNG')
def main():
    Check().feed((ROOT/'report.html').read_text())
    for f,v in load(ROOT/'forecast/seal.json')['files'].items():assert sha(ROOT/f)==v
    for folder,fn in [('decisions','anonymous'),('equivalent','predictions'),('balance_control','predictions')]:
        assert sha(ROOT/folder/(fn+'.json'))==load(ROOT/folder/'seal.json')['predictions']
    for f,v in load(ROOT/'symmetric/forecast/seal.json')['files'].items():assert sha(ROOT/f)==v
    for name in ['new','original']:assert sha(ROOT/f'symmetric/decisions/{name}.json')==load(ROOT/'symmetric/decisions/seal.json')[name]
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and all(not x.startswith('.') and x!='__pycache__' for x in p.relative_to(ROOT).parts))
    manifest=ROOT/'SHA256SUMS.txt';manifest.write_text(''.join(sha(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in files))
    files.append(manifest)
    for label in ('review','full'):
        keep=[p for p in files if label=='full' or (p.suffix in ['.html','.txt','.json'] and (len(p.relative_to(ROOT).parts)<=2 or p.relative_to(ROOT).parts[:2] in [("symmetric","decisions"),("symmetric","forecast")]) and p.relative_to(ROOT).parts[0] not in ('banks','pilot_code') and p!=manifest)]
        out=ROOT.parent/f'path_attribution_{label}.zip'
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
            for f in keep:z.write(f,'path_attribution/'+f.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(out) as z:assert z.testzip() is None
        print(label,len(keep),round(out.stat().st_size/1e6,2),flush=True)
if __name__=='__main__':main()
