# BitDINO: contrastive and DINOv3 runs on a Slurm cluster

One set of weights trained as a full-precision and a ternary ViT-S/8 on ImageNet-100 at 64 px. Everything goes through `slurm.sh`, run on the login node. The GPU machines need no internet and no `nvidia-smi`.

**Status:** the first 11 experiments are finished. For the new ones (`dinov3-check`, `lejepa-check`) the queue was tried with fake training and the trainers with small batches. `bash slurm.sh test` runs their first full-size steps, so don't skip it.

## One command

```bash
git clone https://github.com/aarush-dev/bitssl-cluster.git && cd bitssl-cluster && bash slurm.sh all 4
```

It sets up, checks a GPU, tests, starts training on 4 GPUs and opens the dashboard. It stops at the first problem; run `bash slurm.sh all 4` again to continue.

## The new runs: does the switch help, and why? (2026-12-28)

The method: a ternary student starts from the finished full-precision weights, copies that model for 50 epochs, then learns from its own running average ("the switch").

```bash
# everything in one go; the overfitting test waits for the training to end
git pull && bash slurm.sh setup && bash slurm.sh start 4 dinov3-check lejepa-check && bash slurm.sh overfit && bash slurm.sh watch

# or one by one
git pull
bash slurm.sh setup                                # adds the two saved LeJEPA checkpoints, 0.6 GB; the rest is skipped
bash slurm.sh test                                 # job, about 20 min: real steps of every new kind, and the hours
bash slurm.sh start 4 dinov3-check lejepa-check    # both groups
bash slurm.sh overfit                              # the overfitting test, one GPU; starts by itself after the training
```

Start both groups together: some runs wait for another run's checkpoint, and the other group fills the GPUs meanwhile. `lejepa-check` alone keeps only 2 GPUs busy at first. Give `start` the same names again after a stop.

| Group `dinov3-check` | Question |
|---|---|
| `dinov3-no-copying` | Is copying needed at all, or is the full-precision start plus the student's own average enough? |
| `dinov3-fp-copying`, `dinov3-fp-switch` | Does the switch help a full-precision student just as much? Then it is not about ternary weights |
| `dinov3-common-lowrate`, `dinov3-switch-lowrate` | Does the switch still help when a 10x lower rate keeps more of the full-precision start? |
| `dinov3-fp-alone-200`, `dinov3-ternary-alone-200` | Does plain training for 200 epochs, as long as the full-precision model and the student together, do as well? |

| Group `lejepa-check` | Question |
|---|---|
| `lejepa-fp-alone`, `lejepa-ternary-alone` | The two baselines, continued from their saved epoch-30 checkpoints |
| `lejepa-common-recipe`, `lejepa-switch` | Does the switch work for a method without a teacher? After epoch 50 the student goes on with its own LeJEPA loss |
| `lejepa-no-copying` | The full-precision start with LeJEPA's own loss from the beginning, no copying |

Compare a switch run with the run it left at epoch 50, both at epoch 100. `dinov3-common-recipe` is finished (it ran elsewhere) and is never started here.

Time on the A100s: `dinov3-check` about 29 GPU-hours, from the 132 s per epoch of the finished DINOv3 runs, scoring included. `lejepa-check` roughly 6 to 13, a guess until `bash slurm.sh test` has timed it. Both on 4 GPUs: about 9 to 11 hours, so one 12-hour job may not be quite enough; `start` queues two.

## Or step by step

```bash
git clone https://github.com/aarush-dev/bitssl-cluster.git && cd bitssl-cluster
bash slurm.sh setup           # download and install, about 14 GB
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

From then on, training uploads by itself at every 10th epoch, every kept checkpoint and every score (within about a minute). An upload that fails never stops the training; the dashboard shows it, and it is tried again. If the GPU machines have no internet, the login node uploads instead, also by itself.

## The experiments

`bash slurm.sh list` shows them with their state. Start them by name, one GPU each:

```bash
bash slurm.sh start 2 dinov3-two-step contrastive-ours-both
```

| Experiment | What it is | Folder in `runs/` |
|---|---|---|
| `dinov3-ours` | DINOv3, our method: one set of weights, each precision its own teacher | `v3-ours` |
| `dinov3-fp-alone` | DINOv3, full-precision model trained alone | `v3-fp-alone` |
| `dinov3-ternary-alone` | DINOv3, ternary model trained alone | `v3-ternary-alone` |
| `dinov3-two-step` | DINOv3, ternary model taught by the finished dinov3-fp-alone | `v3-two-step` |
| `dino-ours` | DINO, our method: one set of weights, each precision its own teacher | `e-ours-no-contrastive` |
| `contrastive-ours-both` | DINO, our method + contrastive loss on both students, each matched to its own teacher | `f-ours-both` |
| `contrastive-ours-cross` | DINO + contrastive loss on the ternary student, matched to the full-precision teacher | `a-ours-cross` |
| `contrastive-ours-within` | DINO + contrastive loss on the ternary student, matched to the ternary teacher | `b-ours-within` |
| `contrastive-fp-alone` | DINO + contrastive loss, full-precision model trained alone | `c-fp-alone` |
| `contrastive-ternary-alone` | DINO + contrastive loss, ternary model trained alone | `d-ternary-alone` |

The groups `dinov3-check` and `lejepa-check` are described above; a group name starts all of its experiments.

A finished experiment is never trained again: `start` looks in `runs/` and on Hugging Face, and says what it skips. A half-finished one continues from its last epoch. Folders keep their first names for that reason. A run that needs another run's checkpoint waits for it, and is given up if that run is.

## The check at epoch 20

The four `contrastive-` runs of 2026-12-26, by folder (`a` = `contrastive-ours-cross`, `b` = `contrastive-ours-within`, `c` = `contrastive-fp-alone`, `d` = `contrastive-ternary-alone`):

- `a` should land near 35.7 / 38.5 (full precision) and 36.5 / 38.7 (ternary), k-NN / linear. That is the earlier 4-GPU run.
- Good: `a`'s ternary student beats `d` by at least 1 point, and its full-precision student is within 1 point of `c`.
- If `c` and `d` score the same as `a`, the gain comes from the contrastive loss alone.
- Crossing the precisions matters only if `a` beats `b` by at least 1 point.

## Problems

| What you see | What to do |
|---|---|
| A job stays `PENDING` | `bash slurm.sh status` shows why. `QOS...` or `Assoc...Limit`: ask for fewer GPUs |
| Out of GPU memory | It switches to the low-memory mode by itself and retries. Cards under 60 GB use that mode from the start |
| A run says `failed` | `bash slurm.sh log NAME`, fix it, `bash slurm.sh start 1 NAME` |
| `Disk quota exceeded` | Move the folder to a bigger disk: about 45 GB for the first experiments, 32 GB more for the two new groups |

`src/dino_train.py` (DINO, DINOv3) and `src/train.py` (LeJEPA) have every option documented at the top.
