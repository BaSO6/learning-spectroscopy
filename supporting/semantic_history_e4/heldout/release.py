"""Custodian-only staged hand-off. Invocations publish or reveal exclusively, never both."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import secrets
import sys
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EXCHANGE=ROOT/'exchange'
sys.path.insert(0,str(ROOT/'observer'))
import shared
from score import read_rows, validate_predictions


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write(path, value, lines=False):
    with Path(path).open('x') as f:
        if lines:
            for row in value:
                f.write(json.dumps(row,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
        else:
            json.dump(value, f, indent=2,ensure_ascii=False,allow_nan=False)
            f.write('\n')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(Path(path).read_text())


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Integrity mismatch for {path}')


def get_observers():
    frozen=load(HERE/'observers-frozen.json')
    for name,expected in frozen['sha256'].items():
        check(ROOT/name,expected)
    for manifest in frozen['manifests']:
        m=load(ROOT/manifest)
        for name,expected in m['files'].items():
            check((ROOT/manifest).parent/name,expected)
    for name,expected in load(HERE/'stage1-seal.json')['sha256'].items():
        check(HERE/'original-observer-protocol.md' if name=='observer/protocol.md' else ROOT/name,expected)
    for name,expected in load(HERE/'primitive-addendum-seal.json')['sha256'].items():
        check(HERE/name,expected)
    return frozen


def tensor_hash(theta):
    return sha256(theta.detach().contiguous().numpy().tobytes()).hexdigest()


def batch_serial(batch):
    return {k:v.tolist() for k,v in batch.items()}


def publish():
    from cases import EPISODES, LAWS, QUERIES, objective, transform
    get_observers()
    source_files=['cases.py','release.py','score.py','evaluation.py','observers-frozen.json','protocol.md','primitive-addendum.md']
    write(HERE/'design-seal.json',{'utc':stamp(),'sha256':{n:digest(HERE/n) for n in source_files}})
    rng=secrets.SystemRandom()
    public_ids={name:secrets.token_hex(10) for name in QUERIES}
    signatures={}
    public_batch=shared.make_batch(418030)
    for name,(split,d,statement) in QUERIES.items():
        signatures[public_ids[name]]=dict(**batch_serial(transform(name,public_batch)),description=statement)
    reference={}
    packets=[]
    for init in shared.INITS:
        for episode in EPISODES:
            batch=shared.make_batch(episode)
            for arm in ['posthoc','prospective']:
                theta=shared.start(init,episode,arm)
                for law in LAWS:
                    fn=objective(law,batch)
                    end=theta+shared.step(theta,batch,fn)
                    for name,(split,d,statement) in QUERIES.items():
                        row_id=secrets.token_hex(16)
                        reference[row_id]=dict(id=row_id,arm=arm,init=init,episode=episode,law=law,query=name,
                            d=d,split=split,theta_sha256=tensor_hash(end),equiv_copy=LAWS[law]['equiv_copy'])
                        packets.append(dict(id=row_id,arm=arm,theta=end.tolist(),query=public_ids[name]))
    assert len(reference)==len(packets)
    rng.shuffle(packets)
    main=[dict(id=p['id'],arm=p['arm'],theta=p['theta'],d=reference[p['id']]['d'])
          for p in packets if reference[p['id']]['d'] is not None]
    rng.shuffle(main)
    write(HERE/'row-key.jsonl',list(reference.values()),True)
    (HERE/'row-key.jsonl').chmod(0o600)
    write(EXCHANGE/'signature-input.jsonl',packets,True)
    write(EXCHANGE/'inputs.jsonl',main,True)
    write(EXCHANGE/'signatures.json',signatures)
    write(EXCHANGE/'handoff.json',{'utc':stamp(),'main_rows':len(main),'signature_rows':len(packets),
           'design_sha256':digest(HERE/'design-seal.json'),'key_sha256':digest(HERE/'row-key.jsonl'),
           'sha256':{p:digest(EXCHANGE/p) for p in ['inputs.jsonl','signature-input.jsonl','signatures.json']}})
    print((EXCHANGE/'handoff.json').read_text())


def reveal():
    from cases import objective, transform
    get_observers()
    for name,sha in load(HERE/'design-seal.json')['sha256'].items(): check(HERE/name,sha)
    handoff=load(EXCHANGE/'handoff.json')
    check(HERE/'row-key.jsonl',handoff['key_sha256'])
    for p,h in handoff['sha256'].items(): check(EXCHANGE/p,h)
    refs=load(HERE/'prediction-seals.json')
    for p,h in refs['sha256'].items(): check(ROOT/p,h)
    rows=read_rows(HERE/'row-key.jsonl')
    preds=read_rows(ROOT/refs['main_predictions'])
    sig=read_rows(ROOT/refs['signature_predictions'])
    validate_predictions(preds,[r['id'] for r in rows if r['d'] is not None])
    assert len(sig)==len(rows) and {r['id'] for r in sig}=={r['id'] for r in rows}
    forecast=load(ROOT/refs['main_seal'])
    check(EXCHANGE/'inputs.jsonl',forecast['input_sha256'])
    check(ROOT/refs['main_predictions'],forecast['output_sha256'])
    sig_receipt=load(ROOT/refs['signature_seal'])
    check(EXCHANGE/'signature-input.jsonl',sig_receipt['inputs'])
    check(EXCHANGE/'signatures.json',sig_receipt['signatures'])
    check(ROOT/refs['signature_predictions'],sig_receipt['predictions'])
    check(ROOT/refs['signature_claims'],sig_receipt['claims'])
    # Every forecast is committed before any evaluation episode enters an intervened update.
    write(HERE/'reveal-authorized.json',{'utc':stamp(),'prediction_commits':digest(HERE/'prediction-seals.json'),
            'original_input':digest(EXCHANGE/'handoff.json')})
    grouped={}
    for r in rows:
        grouped.setdefault((r['init'],r['episode'],r['arm'],r['law']),[]).append(r)
    truths=[]
    for (init,ep,arm,law),group in grouped.items():
        batch=shared.make_batch(ep)
        held=shared.make_batch(ep+67000000)
        theta=shared.start(init,ep,arm)
        fn=objective(law,batch)
        u=shared.step(theta,batch,fn)
        endpoint=theta+u
        logits,_=shared.numeric(endpoint,held['x'])
        acc=(logits.argmax(-1)==held['y']).float().mean().item()
        for r in group:
            assert tensor_hash(endpoint)==r['theta_sha256']
            alt_batch=transform(r['query'],batch)
            v=shared.step(theta,alt_batch,fn)
            rho,cos=shared.effects(u,v)
            truths.append(dict(**r,rho=rho,cosine=cos,ordinary_accuracy=acc,
                               counterfactual_update_sha256=tensor_hash(v),
                               factual_displacement_norm=u.norm().item(),alt_displacement_norm=v.norm().item()))
    write(HERE/'truth.jsonl',truths,True)
    print(len(truths),digest(HERE/'truth.jsonl'))


if __name__=='__main__':
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=['publish','reveal'])
    args=cli.parse_args()
    {'publish':publish,'reveal':reveal}[args.stage]()
