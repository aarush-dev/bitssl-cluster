#!/bin/bash
# Downloads for src/overfit.py, on the login node (needs internet), after setup.sh. Safe to run again: finished parts are skipped.
#   bash overfit_setup.sh           the five small datasets (0.9 GB) and every checkpoint that is not in runs/ (1 GB each, up to 14)
#   bash overfit_setup.sh NAME...   the datasets and only these checkpoints; names: python src/overfit.py --list
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
D=bundle/overfit
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
get() {  # url, file, sha256 (or -)
  mkdir -p "$(dirname "$2")"
  if [ ! -f "$2" ]; then
    echo "-> $2"
    curl -fL --retry 5 --retry-delay 3 -C - -o "$2.part" "$1" || return 1
    if [ "$3" != - ] && [ "$(sha "$2.part")" != "$3" ]; then rm -f "$2.part"; echo "BAD CHECKSUM: $2. Run it again."; return 1; fi
    mv "$2.part" "$2"
  fi
}
if [ ! -f $D/data/DONE ]; then
  "$PY" -c "import pyarrow, PIL" 2>/dev/null || PIP_CONFIG_FILE=/dev/null "$PY" -m pip install -q --no-cache-dir --retries 10 --timeout 60 pyarrow==22.0.0 pillow==12.0.0
  H=https://huggingface.co/datasets
  C10=$H/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text
  C100=$H/uoft-cs/cifar100/resolve/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100
  EURO=$H/timm/eurosat-rgb/resolve/b4e28552cd5f3932b6abc37eb20d3e84901ad728/data
  SIGN=$H/tanganke/gtsrb/resolve/ea889fff70dda7b09e94a4b207dded438deca549/data
  FL=$H/Multimodal-Fatima
  get $C10/train-00000-of-00001.parquet $D/raw/cifar10_train.parquet 8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883
  get $C10/test-00000-of-00001.parquet $D/raw/cifar10_test.parquet 841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de
  get $C100/train-00000-of-00001.parquet $D/raw/cifar100_train.parquet 694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23
  get $C100/test-00000-of-00001.parquet $D/raw/cifar100_test.parquet 98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68
  get $EURO/train-00000-of-00001.parquet $D/raw/eurosat_train.parquet ae8a233b3d5ffd2c8197ebe1f6841b3ff10e44c25300af9c34bb6c3bf20b40cb
  get $EURO/test-00000-of-00001.parquet $D/raw/eurosat_test.parquet 6e4eb099d29a06026da2272c209afc5d82af287880199dbc4a78fece7c5939d3
  get $FL/OxfordFlowers_train/resolve/d1d29bfb39747ec33f0ac0daeef78e6331edf1a6/data/train-00000-of-00001-388918bd0a6c51a3.parquet $D/raw/flowers_train.parquet 9f665540a16dd9e65387dc246a11af57128f5b002255e5ab3ad49509a0a541b9
  get $FL/OxfordFlowers_test/resolve/03293f7ccbfe329dc38d5f0f57b4546a93b044d5/data/test-00000-of-00001-12de423fae9ae0e4.parquet $D/raw/flowers_test.parquet 9a5647086eab650636dacbaf688d4db80818330a3bf82743c3d2f3e15794b8de
  get $SIGN/train-00000-of-00001.parquet $D/raw/gtsrb_train.parquet 22f75b0cab6937dab1c82de33f8354ae14d4b42d42b08c94879027b26cb97cb6
  get $SIGN/test-00000-of-00001.parquet $D/raw/gtsrb_test.parquet 2f868c4e7ae887b3aee00c3c6348ac155287e5fb0497f1c7d7683694299c7e67
  mkdir -p $D/data
  "$PY" - $D <<'EOF'
import io, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
D = sys.argv[1]
N = dict(cifar10=(50000, 10000, 10), cifar100=(50000, 10000, 100), eurosat=(16200, 5400, 10), flowers=(1020, 6149, 102), gtsrb=(26640, 12630, 43))
for d, (ntr, nte, nc) in N.items():
    for split, n in (("train", ntr), ("test", nte)):
        f = pq.ParquetFile(f"{D}/raw/{d}_{split}.parquet")
        cols = f.schema_arrow.names
        img, lab = next(c for c in cols if c in ("img", "image")), "fine_label" if "fine_label" in cols else "label"
        px, X, Y = 32 if d.startswith("cifar") else 64, [], []
        for b in f.iter_batches(256, columns=[img, lab]):
            for i, y in zip(b[img].to_pylist(), b[lab].to_pylist()):
                im = Image.open(io.BytesIO(i["bytes"])).convert("RGB")
                if im.size != (px, px):   # the central square, resized
                    s = min(im.size)
                    l, t = (im.width - s) // 2, (im.height - s) // 2
                    im = im.resize((px, px), Image.BICUBIC, box=(l, t, l + s, t + s))
                X.append(np.asarray(im).transpose(2, 0, 1)); Y.append(y)
        X, Y = np.stack(X), np.array(Y, dtype=np.int64)
        assert len(X) == n and set(Y) == set(range(nc)), (d, split, X.shape, len(set(Y)))
        np.save(f"{D}/data/{d}_{split}_x.npy", X); np.save(f"{D}/data/{d}_{split}_y.npy", Y)
        print(d, split, X.shape, flush=True)
EOF
  touch $D/data/DONE; rm -r $D/raw
fi
"$PY" src/overfit.py --list | while read -r name url file sum; do
  [ $# = 0 ] || [[ " $* " == *" $name "* ]] || continue
  [ ! -f "runs/overfit/$name.json" ] || continue   # scored before
  { get "$url/args.json" "$D/ckpt/$name/args.json" - && get "$url/$file" "$D/ckpt/$name/ckpt.pt" "$sum"; } < /dev/null || echo "MISSING: $name (skipped)"
done
echo "OVERFIT SETUP DONE"
