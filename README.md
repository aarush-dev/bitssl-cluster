# BitDINO: contrastive and DINOv3 runs on a Slurm cluster

One set of weights trained as a full-precision and a ternary ViT-S/8 on ImageNet-100 at 64 px. Everything goes through `slurm.sh`, run on the login node. The GPU machines need no internet and no `nvidia-smi`.

**Status:** the queue was only tried with fake training. `bash slurm.sh test` is the first real run of the contrastive baselines, so don't skip it.

## One command

```bash
git clone https://github.com/aarush-dev/bitssl-cluster.git && cd bitssl-cluster && bash slurm.sh all 4
```

It sets up, checks a GPU, tests, starts training on 4 GPUs and opens the dashboard. It stops at the first problem; run `bash slurm.sh all 4` again to continue.

## Or step by step

```bash
git clone https://github.com/aarush-dev/bitssl-cluster.git && cd bitssl-cluster
bash slurm.sh setup           # download and install, about 13 GB
bash slurm.sh gpu             # can a job use a GPU?
bash slurm.sh test            # job: real steps on one GPU, about 20 min
bash slurm.sh log             # follow it, wait for TEST PASSED
bash slurm.sh start 4         # the training, on 4 GPUs
bash slurm.sh watch           # live dashboard
```

`bash slurm.sh` alone lists every command. Jobs past the 12-hour limit continue by themselves. With one GPU: `bash slurm.sh start 1`.

If Slurm asks for an account: `SLURM_ARGS="-A myaccount" bash slurm.sh start 4`.

## Results on Hugging Face

```bash
bash slurm.sh upload
```

Uploads everything in `runs/` to the public repo `<your account>/bitssl-cluster-runs`: scores and logs first, then the checkpoints, and compares the two at the end. The first time it installs the `hf` command and asks for a token with write access. Safe to repeat: only new files are sent. Another repo: `HF_REPO=name/repo bash slurm.sh upload`.

From then on, training uploads by itself at every 10th epoch, every kept checkpoint and every score (within about a minute). An upload that fails never stops the training; the dashboard shows it, and it is tried again. If the GPU machines have no internet, run `bash slurm.sh upload auto` on the login node after `start`.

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

| 4, new on 2026-12-27 | `v3-two-step` | Ternary DINOv3 distilled from the finished full-precision DINOv3, from scratch to epoch 100 |
| | `f-ours-both` | Ours, contrastive loss on both students, each matched to its own precision's teacher, epoch 20 to 100 |

Only one part: `bash slurm.sh start 4 contrastive20`, `contrastive`, `dinov3` or `new` (`bash slurm.sh start 2 new`).

## The check at epoch 20

Look at it while step 2 runs. Don't continue step 3 if joint training adds nothing.

- `a` should land near 35.7 / 38.5 (full precision) and 36.5 / 38.7 (ternary), k-NN / linear. That is the earlier 4-GPU run.
- Good: `a`'s ternary student beats `d` by at least 1 point, and its full-precision student is within 1 point of `c`.
- If `c` and `d` score the same as `a`, the gain comes from the contrastive loss alone.
- Crossing the precisions matters only if `a` beats `b` by at least 1 point.

To skip step 3: `bash slurm.sh stop`, then `bash slurm.sh start 4 dinov3`.

## Problems

| What you see | What to do |
|---|---|
| A job stays `PENDING` | `bash slurm.sh status` shows why. `QOS...` or `Assoc...Limit`: ask for fewer GPUs |
| Out of GPU memory | It switches to the low-memory mode by itself and retries. Cards under 60 GB use that mode from the start |
| A run says `failed` | `bash slurm.sh log <run>`, fix it, `bash slurm.sh start 4` |
| `Disk quota exceeded` | Move the folder to a bigger disk: about 45 GB in total |

`src/dino_train.py` has every option documented at the top.
