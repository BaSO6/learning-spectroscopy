"""Read the public candidate library and opaque support observations from stdin only."""
import json
import math
import sys
lib,support=json.load(sys.stdin)
out={}
for key,rec in support.items():
    mode=rec['mode']
    observed=rec['readouts']
    # Recorded quantities are rounded to five decimals. All compatible candidates must survive.
    errors={k:max(abs(x-y) for x,y in zip(observed,item[mode])) for k,item in lib.items()}
    selected=sorted(k for k,err in errors.items() if err<=5.01e-6)
    # If none match, record an empty confidence set and use the nearest candidate only for forecasting.
    forecast_set = selected or [min(errors,key=errors.get)]
    future={field:[sum(xs)/len(xs) for xs in zip(*(lib[k]['future'][field] for k in forecast_set))]
            for field in ('readouts','coordinates')}
    out[key]={'selected':selected,'prediction':future,'best_support_residual':min(errors.values())}
json.dump(out,sys.stdout,allow_nan=False)
