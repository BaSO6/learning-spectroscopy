set -eu
while [ ! -f data/finished ]; do sleep 10; done
python timeline_check.py
bash launch.sh verify_endpoints.py
