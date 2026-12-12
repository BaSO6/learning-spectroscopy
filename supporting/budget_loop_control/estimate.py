"""Run the frozen 1,920-query estimator with the two-endpoint cohort size."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
file=Path(os.environ.get('BUDGET_PILOT',str(HERE.parent/'budget_pilot')))/'estimate.py'
source=file.read_text()
assert source.count('assert len(est)==20')==1
# The original expects 10 endpoints × 2 channels. All measurements, rules and output formats are preserved.
source=source.replace('assert len(est)==20','assert len(est)==4')
if __name__=='__main__':
    exec(compile(source,str(file),'exec'),{'__file__':str(HERE/'estimate.py'),'__name__':'__main__'})
