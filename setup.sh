#!/bin/bash
# Called by `bash slurm.sh setup`, on the login node (needs internet). Installs Python and PyTorch into env/ and downloads the
# ImageNet-100 arrays and the checkpoints into bundle/. No root. Safe to run again: finished parts are skipped.
set -euo pipefail
cd "$(dirname "$0")"
HF1=https://huggingface.co/aarush22/cvpr-aarush/resolve/90fc58caf3bfcd604fe2c4897d7766473a560f84
HF2=https://huggingface.co/aarush22/cvpr-aarush-2/resolve/6e12cfc8675e0de0fd7525295e38b23c1cba018e
HF1B=https://huggingface.co/aarush22/cvpr-aarush/resolve/381310ca4c0b903eafef71da3d65b538b51f7b88
HF3=https://huggingface.co/aarush22/bitssl-cluster-runs/resolve/fe0ccd7d96ce4dd69027ec1c43d56ee6bc515bb5
PYF=cpython-3.11.18+20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
get() {  # url, file, sha256 (or -)
  mkdir -p "$(dirname "$2")"
  if [ ! -f "$2" ]; then
    echo "-> $2"
    curl -fL --retry 5 --retry-delay 3 -C - -o "$2.part" "$1"
    if [ "$3" != - ] && [ "$(sha "$2.part")" != "$3" ]; then rm -f "$2.part"; echo "BAD CHECKSUM: $2. Run it again."; exit 1; fi
    mv "$2.part" "$2"
  fi
}
echo "== 1 of 2: Python and PyTorch (about 7 GB installed)"
get "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/${PYF/+/%2B}" bundle/python.tar.gz 5f30d27b1b62ad31d6a229d8da25a8d331fecde5ee64f8aef0ed53be0dadd0a3
mkdir -p env; [ -x env/python/bin/python3 ] || tar -xzf bundle/python.tar.gz -C env
PY="$PWD/env/python/bin/python3"
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null
if ! "$PY" -c "import torch, numpy; assert torch.__version__ == '2.11.0+cu128'" 2>/dev/null; then
  "$PY" -m pip install --no-cache-dir --retries 10 --timeout 60 torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
  "$PY" -m pip install --no-cache-dir --retries 10 --timeout 60 numpy==2.3.5
fi
"$PY" -c "import torch, numpy; print('PyTorch', torch.__version__, 'installed')"

echo "== 2 of 2: images and checkpoints (about 9 GB)"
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
get $HF1B/bitssl/dual4/dino-xnce-both/args.json bundle/init/f-ours-both/args.json -
get $HF1B/bitssl/dual4/dino-xnce-both/log.jsonl bundle/init/f-ours-both/log.jsonl -
get $HF1B/bitssl/dual4/dino-xnce-both/ckpt.pt bundle/init/f-ours-both/ckpt.pt baaa9acf7cf7c0fcafcc39709cdbe9d5314c0a4601085473ddadace625a385e3
get $HF3/v3-fp-alone/ckpt_ep100.pt bundle/teacher_v3_fp.pt 5d914fbf1915fbaaa2f17c39bdb5d7df6b12dfbec6161008e4120b0dc619e5f2
init lejepa-fp-alone $HF1B/bitssl/lejepa/fp 7d611dd3273446569b947d47d38fd3ef341cb6c890e8b3b75f8bc37cd05feb47   # the two LeJEPA runs, saved at epoch 30 of 100
init lejepa-ternary-alone $HF1B/bitssl/lejepa/ternary 9e14e29148b14fee42ece37a10467e0af579c88accfd757ee46fa6db1237b951
ln -sfn bundle/data data
echo; echo "SETUP DONE. Next: bash slurm.sh gpu"
