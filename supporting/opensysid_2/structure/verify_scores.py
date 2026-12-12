"""Independently verify the four/eight-action endpoint scores against the anonymous presubmission and the intervention record."""
import json
from pathlib import Path
import numpy as np
import curves as c


def main():
    folder=c.HERE
    with np.load(c.DATA/"test.npz") as truth,np.load(folder/"endpoint-submission.npz") as submission,np.load(folder/"fresh-interventions.npz") as fresh,np.load(folder/"dictionary.npz") as dictionary:
        supplied=json.loads((folder/"endpoint-submission-seal.json").read_text())
        assert c.sha(folder/"endpoint-submission.npz")==supplied["predictions"]
        res=json.loads((folder/"results.json").read_text())["arms"]
        newer=json.loads((folder/"fresh-results.json").read_text()); report={}
        for a in ("A","C"):
            keep=(truth["arm"]==a)&(truth["task"]==2)&(truth["family"]>=2)
            ids=truth["id"][keep]
            indices={code:i for i,code in enumerate(submission[a+"_id"])}
            subset=np.array([indices[k] for k in ids])
            exp=truth["curve"][keep][:,c.ODD]
            meta=np.column_stack([truth[k][keep] for k in ("seed","episode","family","task")])
            fresh_rows=np.column_stack([fresh[a+"_"+k] for k in ("seed","episode","family","task")])
            assert np.array_equal(meta,fresh_rows)
            diffs={}
            for action,real,expected in (("four",exp,res[a]["curves"]["metrics"]["endpoint"]["normalized_mse"]["value"]),
                                         ("eight",fresh[a+"_truth"],newer[a]["curves"]["normalized_mse"]["endpoint"]["value"])):
                point=submission[a+"_"+action][subset]
                sq=np.sum((point-real)**2,axis=(1,2))
                denominator=np.maximum(np.sum(real.astype(float)**2,axis=(1,2)),float(dictionary[a+"_floor"])*real.shape[1]*real.shape[2])
                value=float((sq/denominator).mean())
                diffs[action]=abs(value-expected)
            assert max(diffs.values())<1e-6, diffs
            report[a]=diffs
    return report


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
