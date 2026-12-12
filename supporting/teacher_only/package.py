"""Validate provenance and pack experiment files without cache directories."""
from pathlib import Path
import base64, hashlib, zipfile
from html.parser import HTMLParser
from readout import sha,load,ROOT
class ReportCheck(HTMLParser):
    def handle_starttag(self,t,attrs):
        d=dict(attrs)
        if t=='a':assert (ROOT/d['href']).is_file(),d
        if t=='img':assert base64.b64decode(d['src'].split(',')[1]).startswith(b'\x89PNG')
def run():
    ReportCheck().feed((ROOT/'report.html').read_text())
    assert all(sha(ROOT/f)==h for f,h in load(ROOT/'predictions/seal.json')['sha256'].items())
    assert sha(ROOT/'calibration/blind.json')==load(ROOT/'calibration/seal.json')['blind']
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and all(x!='__pycache__' and not x.startswith('.') for x in p.relative_to(ROOT).parts))
    manifest=ROOT/'SHA256SUMS.txt';manifest.write_text(''.join(sha(p)+'  '+str(p.relative_to(ROOT))+'\n' for p in files))
    files.append(manifest)
    for tag,group in [('review',[p for p in files if p.suffix in ('.json','.html','.txt') and len(p.relative_to(ROOT).parts)<=2 and (p.parent.name not in ('huawei','zenith') or p.name=='commitments.txt') and p.name!='SHA256SUMS.txt']),('full',files)]:
        output=ROOT.parent/f'teacher_only_{tag}.zip'
        with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p in group:z.write(p,'teacher_only/'+p.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(output) as z:assert z.testzip() is None
        print(tag,len(group),round(output.stat().st_size/1e6,2))
if __name__=='__main__':run()
