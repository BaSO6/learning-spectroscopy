import json
from pathlib import Path
from datetime import datetime,timezone
def t(p):
    return datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat()
d=Path('data')
commit=d/'commit.json'
freeze=d/'laws_frozen.json'
events={'key_commit_utc':t(commit),'all_laws_frozen_utc':t(freeze),'tasks':[]}
for arm in ('untouched','task_only','structured'):
    pub=d/'public'/f'{arm}.json';law=d/'frozen'/f'{arm}.json'
    assert t(commit)<=t(pub)<=t(law)<=t(freeze)
    for task in range(3):
        r=d/'predictions'/arm/f'{task}_receipt.json';s=d/'scores'/arm/f'{task}.json'
        for method in ('recovered','linear','no_history','independent'):
            p=d/'predictions'/arm/f'{task}_{method}.json'
            assert t(freeze)<=t(p)<=t(r)<=t(s)
        events['tasks'].append(dict(arm=arm,task=task+1,support_saved_utc=t(pub),law_saved_utc=t(law),predictions_committed_utc=t(r),score_saved_utc=t(s)))
(d/'checks'/'timeline.json').write_text(json.dumps(events,indent=2))
