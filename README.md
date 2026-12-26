# BitDINO: contrastive and DINOv3 runs for an offline GPU machine

One set of weights trained as a full-precision and a ternary ViT-S/8 on ImageNet-100 at 64 px. Works with one GPU or several (one run per GPU), needs no internet, no root and no `nvidia-smi`; also runs under Slurm.

**Status:** the scripts, and the contrastive loss for runs B, C and D, have not been run yet. Run `bash check.sh --bench` before the long run.

## 0. Does the GPU work at all?

One file, needs only `python3` (no PyTorch, no `nvidia-smi`, nothing to install):

```bash
curl -sL https://raw.githubusercontent.com/aarush-dev/bitssl-cluster/main/gpu_test.py | python3 -
```

Without internet, copy `gpu_test.py` over and run `python3 gpu_test.py`.

## 1. On a machine with internet

```bash
git clone https://github.com/aarush-dev/bitssl-cluster.git && cd bitssl-cluster
bash fetch.sh                 # about 10 GB: Python, PyTorch, data, checkpoints
```

Copy the whole folder to the GPU machine. If that machine already has PyTorch 2.5 or newer, use `bash fetch.sh --no-env` here and `export BITSSL_PYTHON=/path/to/python` there.

## 2. On the GPU machine

```bash
bash install.sh               # once; also checks that PyTorch sees the GPU
bash check.sh --bench         # times real steps, estimates the hours
bash start.sh                 # starts in the background, survives logout
```

### On a Slurm cluster

Run everything on the login node; `slurm.sh` asks for the GPUs. Don't use `start.sh` there.

```bash
bash fetch.sh && bash install.sh     # on the login node, not with sbatch: it needs internet
bash slurm.sh test            # one GPU, about 20 min: does it work, how long will it take
bash slurm.sh start 4         # 4 GPUs, everything; continues by itself past the 12-hour limit
bash slurm.sh status
bash slurm.sh stop
```

## 3. Watch and control

```bash
python3 dash.py               # live dashboard, Ctrl+C closes only the dashboard
python3 dash.py --once        # print once
tail -f runs/a-ours-cross/train.log
bash stop.sh                  # stop; bash start.sh continues from the last epoch
bash pack.sh                  # scores and logs in one small file
```

After a reboot, a crash or a time limit: `bash start.sh` again.

## What runs, in this order

| Step | Run | What it is |
|---|---|---|
| 1, to epoch 20 | `a-ours-cross` | Ours: ternary student matched to the full-precision teacher |
| | `c-fp-alone` | Full precision alone + ordinary contrastive loss |
| | `d-ternary-alone` | Ternary alone + ordinary contrastive loss |
| | `b-ours-within` | Ours, not crossing: ternary student matched to the ternary teacher |
| 2, to epoch 100 | `v3-ours`, `v3-ternary-alone`, `v3-fp-alone` | DINOv3 recipe, continued from epoch 20 |
| | `e-ours-no-contrastive` | Ours without the contrastive loss, continued from epoch 30 |
| 3, to epoch 100 | `a`, `c`, `d`, `b` | The contrastive runs, continued |

Only one part: `bash start.sh contrastive20`, `contrastive` or `dinov3`.

## The check at epoch 20

Look at it while step 2 runs. Don't continue step 3 if joint training adds nothing.

- `a` should land near 35.7 / 38.5 (full precision) and 36.5 / 38.7 (ternary), k-NN / linear. That is the earlier 4-GPU run.
- Good: `a`'s ternary student beats `d` by at least 1 point, and its full-precision student is within 1 point of `c`.
- If `c` and `d` score the same as `a`, the gain comes from the contrastive loss alone.
- Crossing the precisions matters only if `a` beats `b` by at least 1 point.

To skip step 3: `bash stop.sh`, then `bash start.sh dinov3`.

## Problems

| What you see | What to do |
|---|---|
| `nvidia-smi` doesn't work | Ignore it if `bash check.sh` says READY |
| `PyTorch can't see a GPU` | The driver itself is broken or older than 525; an admin has to fix or reboot it |
| Out of GPU memory | It switches to the low-memory mode by itself and retries. Cards under 60 GB use that mode from the start |
| A run says `failed` | `tail -50 runs/<name>/train.log`, fix it, `bash start.sh` |

`src/dino_train.py` has every option documented at the top.
