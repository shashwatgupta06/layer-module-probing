#!/usr/bin/env bash
# Downloads for experiment 02 (resumable). Usage: bash scripts/download_exp02.sh <name>
set -u
cd "$(dirname "$0")/.."
get() { for i in $(seq 1 20); do curl -sS -L -C - --retry 5 --retry-delay 10 -o "$2" "$1" && return 0; echo "retry $i $2"; sleep 15; done; return 1; }
case "$1" in
  sketch)    get http://csr.bu.edu/ftp/visda/2019/multi-source/sketch.zip data/dl/sketch.zip && unzip -q -o data/dl/sketch.zip -d data/domainnet ;;
  quickdraw) get http://csr.bu.edu/ftp/visda/2019/multi-source/quickdraw.zip data/dl/quickdraw.zip && unzip -q -o data/dl/quickdraw.zip -d data/domainnet ;;
  aircraft)  get https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz data/dl/aircraft.tar.gz && tar -xzf data/dl/aircraft.tar.gz -C data/aircraft ;;
  iwildcam)  get https://worksheets.codalab.org/rest/bundles/0x6313da2b204647e79a14b468131fcd64/contents/blob/ data/dl/iwildcam_v2.0.tar.gz && mkdir -p data/iwildcam/iwildcam_v2.0 && tar -xzf data/dl/iwildcam_v2.0.tar.gz -C data/iwildcam/iwildcam_v2.0 ;;
esac
echo "DONE $1 exit $?"
