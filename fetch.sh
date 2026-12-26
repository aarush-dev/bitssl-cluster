#!/bin/bash
# Run on a machine WITH internet. Downloads everything the offline machine needs into bundle/ (about 10 GB): Python, PyTorch,
# the ImageNet-100 arrays and the checkpoints to continue from. Safe to run again: finished files are skipped.
#   bash fetch.sh            everything
#   bash fetch.sh --no-env   data and checkpoints only (the offline machine already has PyTorch)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"   # under sbatch, $0 is a copy in a system folder
HF1=https://huggingface.co/aarush22/cvpr-aarush/resolve/90fc58caf3bfcd604fe2c4897d7766473a560f84
HF2=https://huggingface.co/aarush22/cvpr-aarush-2/resolve/6e12cfc8675e0de0fd7525295e38b23c1cba018e
PYF=cpython-3.11.18+20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
get() {  # url, file, sha256 (or -)
  mkdir -p "$(dirname "$2")"
  if [ ! -f "$2" ]; then
    echo "-> $2"
    curl -fL --retry 5 --retry-delay 3 -C - -o "$2.part" "$1"
    if [ "$3" != - ] && [ "$(sha "$2.part")" != "$3" ]; then rm -f "$2.part"; echo "BAD CHECKSUM: $2. Run fetch.sh again."; exit 1; fi
    mv "$2.part" "$2"
  fi
}
get $HF1/data/train_y.npy bundle/data/train_y.npy d6d8bddb267de0e776fbcbfdb9c1c5d4f96f672e2cdd7c1c4dc38d5127f502b6
get $HF1/data/validation_y.npy bundle/data/validation_y.npy c6ca6da13ca7850b3a431eb3d83dee81921417f49b95657aef0a69f7a28c781d
get $HF1/data/validation_x80.npy bundle/data/validation_x80.npy fb82da70c3e9754d4821355bfd2a3cdb57283ba1865ac3882c740d53a4f1bf9e
get $HF1/data/train_x80.npy bundle/data/train_x80.npy 46d3e8f0a35bc5fb9b7c8193e30bdd244625e09a6ee48e28d2dc0b1365c1acc0
init() {  # name, url of the run folder, sha256 of its checkpoint
  get "$2/args.json" "bundle/init/$1/args.json" -
  get "$2/log.jsonl" "bundle/init/$1/log.jsonl" -
  get "$2/ckpt.pt" "bundle/init/$1/ckpt.pt" "$3"
}
init e-ours-no-contrastive $HF1/bitssl/dual/dino-owntarget d0a9dd38f71d99c11ee281c844282356d602d0049064ed0207f99fa4aefd6619
init v3-ours $HF2/bitssl/dinov3/dual-noc 631d2732f8e393c1dd2ee5c2e55dc064265d491b707b48e18b1335fa062618de
init v3-fp-alone $HF2/bitssl/dinov3/fp 547736367ee4ce75daf20f9d63e31efa3b44f1221b9bfdc7c55c1689a8ebecf1
init v3-ternary-alone $HF2/bitssl/dinov3/t-ep20 542558aee3927bd4f0872851da0a767e91b0afdffd025a8510033da2f50ae40a
if [ "${1:-}" != --no-env ]; then
  get "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/${PYF/+/%2B}" "bundle/python.tar.gz" 5f30d27b1b62ad31d6a229d8da25a8d331fecde5ee64f8aef0ed53be0dadd0a3
  P=(); for t in manylinux_2_28 manylinux_2_27 manylinux_2_26 manylinux_2_24 manylinux_2_17 manylinux2014 manylinux_2_12 manylinux2010 manylinux_2_5 manylinux1 linux; do P+=(--platform ${t}_x86_64); done
  PIP=python3
  if [ "$(uname -sm)" = "Linux x86_64" ]; then   # the downloaded Python: a system pip can be too old for --platform lists
    mkdir -p env; [ -x env/python/bin/python3 ] || tar -xzf bundle/python.tar.gz -C env
    PIP=env/python/bin/python3
  fi
  "$PIP" -m pip download -d bundle/wheels --python-version 3.11 --implementation cp --only-binary=:all: "${P[@]}" --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
fi
echo; echo "DONE: $(du -sh bundle | cut -f1) in bundle/. Copy this whole folder to the offline machine, then: bash install.sh"
