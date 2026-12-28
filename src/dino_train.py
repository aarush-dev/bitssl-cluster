"""bitssl/dino: BitDINO's train.py (../train.py at the cvpr-aarush root), copied for the bitssl mechanism tests.
Changes from BitDINO, nothing else: run folder = --arm (relative to bitssl/), strict train/test split (core.load_data),
--desc, DONE written at --stop_ep, and two teachers:
  LC      EMA of the latent weights, forward on them clamped to the ternary range [-s, s] (s = absmean scale)
  --tckpt a frozen, separately trained full-precision DINO network (its EMA teacher and center) as the teacher:
          full-precision forward with full-precision activations, no EMA update (distillation baseline). Also with --recipe v3
          --init_tckpt 1: the student starts from that network's weights
  --init_from C  a new run, student and EMA teacher start from C's final model (its EMA teacher), no frozen network
  --branch C     a run without its own checkpoint goes on from C (student, optimizer, epoch, RNG); its EMA teacher starts as a copy
          of the student. After a --tckpt run: the switch from copying the frozen network to learning from its own average

BitDINO pilot: DINO self-supervised ViT trained from scratch with ternary or binary weights.

An arm is (weight bits, teacher mode):
  bits  fp | t (ternary, absmean) | b (binary, sign around mean)
  teacher
    LF  EMA of the student's latent FP weights, forward in full precision
    LT  EMA of the student's latent FP weights, forward quantized like the student
    LK  EMA of the student's latent FP weights, forward at k-bit (--tbits), between LT and LF
    SF  EMA of the student's quantized weights Q(w), forward in full precision
    LC  EMA of the student's latent FP weights, forward on them clipped to the ternary range (bitssl)
--pq p (bitssl/fix): student trained at both precisions. Per BitLinear per step, with probability p the rounded
       forward (ternary weights with STE, 8-bit activations), else the latent / full-precision one. Eval unchanged.
--pq_norm 1: with --pq / --dual, the latent branch's weights rescaled per tensor to ||Q(w)||_F (scale detached).
--dual l: loss = L(student in its own precision) + l * L(student in the other one), same crops and teacher output.
--ste_clip 1 (bitssl/fix): hard-tanh straight-through gradient for the ternary student, as train.py --ste_clip: forward
       ternary, weight gradient only where |w| <= s (s = the absmean scale). Student only, ternary only.
--split f (bitssl/fix): both precisions in ONE pass. In every training forward of the student, in each chunk of
       --bs rows (one crop view of the batch's images), the first f of the images run ternary (ternary weights with STE,
       8-bit activations), the rest latent / full precision; so an image has the same precision in all its crops.
       Cost of plain training. Excludes --pq / --dual. Eval unchanged.
--own_teacher 1 (bitssl/dual, dualmodel/IMPL.md): with --bits fp --tround t --dual, each pass predicts the teacher in
       its own precision: the full-precision pass the teacher's full-precision forward (full-precision activations), the
       ternary pass its ternary forward (8-bit activations), each teacher precision with its own center. knn_t = the
       full-precision teacher, knn_tq = the teacher made ternary.
--fp_lora r (bitssl/dual): with --own_teacher, or alone on the full-precision-only recipe (parameter-matched baseline),
       every encoder BitLinear gets a rank-r term U @ V that only its full-precision forward adds to the weights (core.add_private); weight decay --qwd, in the teacher's EMA. Logs
       uv_rel_w, uv_rel_q (mean ||U @ V|| / ||W||, / ||W - Q(W)||), per layer in <arm>/uv_rel.jsonl.
--switch 1 (bitssl/dual; cut by the red team, never screened): with --own_teacher, one LayerNorm affine and BitLinear bias per precision, and a
       per-output-channel gain on the ternary weights (core.add_private), all in the teacher's EMA.
--twin 1 (bitssl/dual, no sharing): with --bits fp alone, a second, separate ternary network in the same run (own optimizer
       and gradient clip; same batches, crops and drop-path draws, so the run's RNG stream is a plain run's), trained ONLY by
       DINO distillation: its loss is the DINO loss to the full-precision teacher's output, the same targets as the
       full-precision student (as --tckpt, teacher trained in the run). Nothing flows back: the full-precision side is the
       full-precision-only recipe. knn_sq = the ternary student (the ternary model), knn_tq = its EMA, evaluation only (no
       forward in training); loss_aux = the ternary network's loss.
--gap_probe N: measurement only: from the run's checkpoint, the loss in each precision on N training batches (same
       crops and drop path), to <arm>/gap_probe.json (own = the student's own precision, as train.py --gap_probe). With
       --own_teacher, both forwards against both teacher forwards: fp_vs_tfp, t_vs_tfp, fp_vs_tt, t_vs_tt (forward _vs_
       teacher forward, each target with its own center; own = fp_vs_tfp, other = t_vs_tt).
Dual-model search, round 2 (bitssl/dual2, dualmodel2/IMPL.md), all with --own_teacher; flip_s and flip_t are logged with it:
--route m --band b: as train.py (core.routed_backward): band = ||w|/s - 0.5| < b; m = 1: interior weights only the
       full-precision gradient, band weights only the ternary one; m = 2: interior only full precision, band both.
--alt 1: one pass per step, one teacher forward: first step full precision, next step ternary (--dual weight), and so on.
       Only the active teacher forward's center updates. EMA every step. loss and loss_aux are read on it % 20 in (0, 1).
--own_head 1: one DINO head per precision, duplicated at init (head_t), each with its EMA in the teacher.
--dis_weight 1: each pass's per-image loss times d / mean(d), d = KL(full-precision teacher || ternary teacher) of the
       sharpened softmaxes, summed over the two global crops.
--cross c: each pass's target = (1 - c) * own teacher softmax + c * the other one. No extra forward.
Second batch (dualmodel2/SHORTLIST2.md), with --own_teacher:
--line 1: one pass per step at a point of the segment W -> Q(W): alpha from core.set_line, the same in every encoder layer; the
       teacher at the same alpha on its own weights; 8-bit activations from alpha 0.5, center: centerv below 0.5, centerq from it.
--tq_coarse 1: the ternary pass sees only the local crops; its targets stay the ternary teacher's two global crops.
       2: only the first two local crops.
--crop_split 1: the student crops are split between the passes: one gets global crop i and three local crops, the other global crop 1 - i
       and the other three; i = step % 2. Both teacher forwards still see both global crops. About 1.16x one plain run.
--xnce w: plus w * InfoNCE, the DINO losses unchanged: query = the student's CLS of one global crop through its own MLP (xhead, training only),
       key = the teacher's CLS of the other global crop, minus the batch mean; positive = the same image, negatives = the rest of the batch;
       temperature 0.2. Logs loss_x. With --own_teacher the query is the ternary student and --xkey picks the teacher: fp (across the
       precisions) or t (within ternary). Without it (one model trained alone) student and teacher are that model's.
WORLD_SIZE / RANK in the environment (one visible GPU each): one batch split over GPUs. Every rank draws the same batch and crops and keeps its
       slice; gradients, centers and the --xnce keys are shared, so the batch size and the objective are the single-GPU run's.
--seq 1: Adam step between the passes: full-precision pass, step, ternary pass at the updated W, step. One EMA update per batch.
       2: the ternary pass first (--dual weight), then the full-precision pass at the updated W. Checked by dualmodel2/seq_check.py.
Every --own_teacher run logs s_rel (mean s / s at init), zero_share, wq_norm, beyond_s each epoch (core.cell_log).
Round 3 (bitssl/dual3, dualmodel3/IMPL.md), default off, on every recipe unless stated:
--stem hmlp, --ffn swiglu, --branch_norm 1: as train.py (core.HMLP, Block here).
--pass_views 1: with --own_teacher, the ternary pass and its teacher forward get their own crops of the same images, seeded by
       the step. The first pass's stream stays the bar's; drop path still replays.
--low_mem 1: backward on the fly, the same gradient at about half the peak: per pass, and inside a pass on the global crops, then on
       the local crops. The loss is a sum over student crops against fixed targets, so the terms separate. One clip, one Adam step.
--pool mean: no CLS token; the head and every readout take the mean of the patch tokens.
--teacher_weak 1: the teacher sees the same geometric global crops as the student, without blur, solarization and jitter.
Every run with a low-bit network also logs tmis_cos / tmis_norm (teacher head outputs, latent vs rounded weights).
DINOv3 arm (bitssl/dinov3, dinov3/IMPL.md has every component, its official file:line and each deviation):
--recipe v3: DINOv3's IN-1k recipe (configs/train/vitl_im1k_lin834.yaml) ported from facebookresearch/dinov3 @ 6876159, on the
       same BitLinear ViT-S/8, 64/32 px, ImageNet-100, batch 512. Loss = DINO local + DINO global (no diagonal) + 0.1 x 2 KoLeo
       (pre-head CLS of the global crops, 64 images per group) + iBOT on masked global-crop patches; Sinkhorn-Knopp (3 iterations)
       targets for both; separate DINO and iBOT heads (65536 prototypes, no weight norm, full precision); block masking of half the
       global crops (ratios linspace(0.1, 0.5)), learned mask token; RoPE (base 100) instead of position embeddings; LayerScale
       1e-5; drop path 0.1 by sample subset in every block; LayerNorm eps 1e-6; 2 global (0.32-1) + 8 local (0.05-0.32) bicubic
       crops, DINOv3's colour jitter with hue; AdamW, lr 1e-3 x 4 sqrt(512 / 1024), layer decay 0.9, patch embedding lr x 0.2,
       last layer frozen in epoch 0, gradient clip 3 per backbone / head, momentum 0.992 -> 1. --qwd stays on the BitLinear
       latent weights. The --dual --own_teacher one-run recipe: each pass its own teacher forward and Sinkhorn-Knopp targets.
       Logs dino_local, dino_global, koleo, ibot (with --dual also *_t, the ternary pass). Defaults of --lr, --nlocal, --out_dim,
       --mom, --gmin, --lmax change with the recipe; v1 (default) is unchanged.
--registers N: v3, N storage (register) tokens, not rotated by RoPE (DINOv3 7B: 4; IN-1k config: 0).
--rope_jitter s: v3, the student's RoPE coordinates times a log-uniform factor in [1/s, s] per axis, drawn per block (7B: 2).
"""
import argparse, copy, json, math, os, random, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--arm", required=True)
p.add_argument("--bits", choices=["fp", "t", "b"], required=True)
p.add_argument("--teacher", choices=["LF", "LT", "SF", "LK", "LC"], default="LF")
p.add_argument("--tckpt", default="", help="frozen full-precision DINO checkpoint used as the teacher (no EMA)")
p.add_argument("--init_tckpt", type=int, default=0, help="1 = the student starts from --tckpt's weights (backbone and heads), not from random ones")
p.add_argument("--init_from", default="", help="a new run whose student and running-average teacher start from this checkpoint's final model (its teacher); no frozen model")
p.add_argument("--branch", default="", help="a new run that goes on from this checkpoint (student, optimizer, epoch, random state) with a copy of the student as its running-average teacher; a resumed run ignores it")
p.add_argument("--desc", default="", help="plain-words run description for the dashboard")
p.add_argument("--tbits", type=int, default=4, help="teacher weight bits for LK (per-output-channel absmax)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--bs", type=int, default=512)
p.add_argument("--lr", type=float, default=None, help="v1: per 256 images, default 5e-4; v3: before sqrt_wrt_1024, default 1e-3")
p.add_argument("--dim", type=int, default=384)
p.add_argument("--depth", type=int, default=12)
p.add_argument("--heads", type=int, default=6)
p.add_argument("--patch", type=int, default=8)
p.add_argument("--gres", type=int, default=64)
p.add_argument("--lres", type=int, default=32)
p.add_argument("--nlocal", type=int, default=None, help="default 6 (v1), 8 (v3)")
p.add_argument("--out_dim", type=int, default=None, help="default 4096 (v1), 65536 (v3)")
p.add_argument("--mom", type=float, default=None, help="default 0.99 (v1), 0.992 (v3)")
p.add_argument("--gmin", type=float, default=None, help="global crop min area, default 0.25 (v1), 0.32 (v3)")
p.add_argument("--lmax", type=float, default=None, help="local crop max area, default 0.25 (v1), 0.32 (v3)")
p.add_argument("--wd_end", type=float, default=0.4)
p.add_argument("--qwd", type=float, default=0.05, help="constant wd on BitLinear latent weights (BitNet: high wd inflates flips)")
p.add_argument("--eval_every", type=int, default=10)
p.add_argument("--max_steps", type=int, default=0, help="stop early (benchmarking)")
p.add_argument("--compile", type=int, default=1)
p.add_argument("--ls", type=float, default=0.0, help="LayerScale init on residual branches (0 = off)")
p.add_argument("--qknorm", type=int, default=0, help="LayerNorm on per-head queries and keys")
p.add_argument("--perchan", type=int, default=0, help="per-output-channel weight scales for ternary/binary")
p.add_argument("--qpull", type=float, default=0.0, help="penalty pulling latent weights toward their quantized values")
p.add_argument("--tt0", type=float, default=0.04, help="teacher temperature at start")
p.add_argument("--tt1", type=float, default=0.07, help="teacher temperature after warmup (30% of epochs)")
p.add_argument("--tblend", type=float, default=-1.0, help="teacher weights = Q(w) + a*(w - Q(w)); 0 = rounded, 1 = full precision")
p.add_argument("--switch_ep", type=int, default=0, help="rounded teacher until this epoch, then full precision")
p.add_argument("--skip0", type=int, default=0, help="skip the step-0 evaluation (saves ~1 min)")
p.add_argument("--tround", default="", help="full-precision student only: run the teacher rounded to these bits (t or b), A8 activations")
p.add_argument("--fullq", type=int, default=0, help="also quantize the patch embedding and the whole DINO head (every matrix multiply low-bit)")
p.add_argument("--probe_kl", type=int, default=0, help="print teacher FP-vs-quantized KL for this many steps, then exit")
p.add_argument("--pq", type=float, default=0.0, help="student: per layer per step, rounded forward with this probability, else latent")
p.add_argument("--pq_norm", type=int, default=0, help="1 = with --pq / --dual, latent branch rescaled to ||Q(w)||_F")
p.add_argument("--ste_clip", type=int, default=0, help="1 = ternary student's weight gradient only where |w| <= absmean")
p.add_argument("--split", type=float, default=0.0, help="one pass: first f of each crop chunk's images ternary, rest full precision")
p.add_argument("--dual", type=float, default=0.0, help="loss = L(own precision) + this * L(other precision), same batch")
p.add_argument("--own_teacher", type=int, default=0, help="1 = each --dual pass predicts the teacher in its own precision")
p.add_argument("--fp_lora", type=int, default=0, help="rank of a full-precision-only U @ V on every encoder BitLinear")
p.add_argument("--switch", type=int, default=0, help="1 = LayerNorm affine, bias and ternary gain per precision")
p.add_argument("--twin", type=int, default=0, help="1 = a separate ternary network, trained by distillation from the teacher")
p.add_argument("--route", type=int, default=0, choices=[0, 1, 2], help="gradients by cell: 1 = interior fp, band ternary; 2 = interior fp, band both")
p.add_argument("--band", type=float, default=0.1, help="--route: half-width of the band around |w| = s / 2, in units of s")
p.add_argument("--alt", type=int, default=0, help="1 = one pass per step, alternating precision")
p.add_argument("--own_head", type=int, default=0, help="1 = one DINO head per precision")
p.add_argument("--dis_weight", type=int, default=0, help="1 = per-image loss weighted by the two teacher forwards' KL")
p.add_argument("--cross", type=float, default=0.0, help="share of the other precision's teacher forward in each pass's target")
p.add_argument("--line", type=int, default=0, help="1 = one pass per step, at a sampled point between W and Q(W)")
p.add_argument("--tq_coarse", type=int, default=0, choices=[0, 1, 2], help="the ternary pass on the local crops only: 1 = all, 2 = the first two")
p.add_argument("--xnce", type=float, default=0.0, help="weight of the ternary student -> full-precision teacher InfoNCE, own head")
p.add_argument("--xkey", choices=["fp", "t"], default="fp", help="--xnce with --own_teacher: the teacher forward that gives the keys")
p.add_argument("--xnce_fp", type=int, default=0, help="1: the full-precision student gets the --xnce loss too, same weight and head, keys from the full-precision teacher")
p.add_argument("--crop_split", type=int, default=0, help="1 = each pass gets one global crop and half the local crops, none shared")
p.add_argument("--seq", type=int, default=0, choices=[0, 1, 2], help="optimizer step between the two passes: 1 = full precision first, 2 = ternary first")
p.add_argument("--stem", choices=["linear", "hmlp"], default="linear", help="patch embedding: hmlp = two non-overlapping stages")
p.add_argument("--ffn", choices=["gelu", "swiglu"], default="gelu", help="encoder block MLP")
p.add_argument("--branch_norm", type=int, default=0, help="1 = a LayerNorm at the end of each residual branch")
p.add_argument("--pass_views", type=int, default=0, help="1 = the ternary pass and its teacher forward get their own crops of the same images")
p.add_argument("--pool", choices=["cls", "mean"], default="cls", help="readout and head input; mean = no CLS token")
p.add_argument("--teacher_weak", type=int, default=0, help="1 = teacher global crops without blur, solarization, jitter")
p.add_argument("--low_mem", type=int, default=0, help="1 = backward per pass and per crop group, same gradient, lower peak")
p.add_argument("--gap_probe", type=int, default=0, help="measurement only: own vs other precision loss on N batches")
p.add_argument("--stop_ep", type=int, default=0, help="exit after this many epochs (probe runs on the full schedule)")
p.add_argument("--recipe", choices=["v1", "v3", "v3s"], default="v1", help="v3 = DINOv3's IN-1k recipe (dinov3/IMPL.md); v3s = v3 objective and model at the v1 scale settings")
p.add_argument("--registers", type=int, default=0, help="v3: storage (register) tokens")
p.add_argument("--uv_lr", type=float, default=1.0, help="v3: lr multiplier on the --fp_lora U, V (0.35 = the v1 peak lr / the v3 peak lr)")
p.add_argument("--rope_jitter", type=float, default=0.0, help="v3: RoPE box jitter s, coords times log-uniform [1/s, s]; 0 = none")
args = p.parse_args()
V3 = args.recipe in ("v3", "v3s")
V3S = args.recipe == "v3s"   # v1 lr rule, prototypes, crops, momentum; no layer decay, patch-embed lr x 0.2 or LayerScale
for k, v1, v3 in (("lr", 5e-4, 1e-3), ("nlocal", 6, 8), ("out_dim", 4096, 65536), ("mom", 0.99, 0.992), ("gmin", 0.25, 0.32), ("lmax", 0.25, 0.32)):
    if getattr(args, k) is None:
        setattr(args, k, v3 if V3 and not V3S else v1)
assert not V3 or not (args.alt or args.line or args.seq or args.twin or args.route or args.own_head or args.dis_weight or args.cross
                      or args.tq_coarse or args.pass_views or args.switch or args.pq or args.split or args.ste_clip or args.qpull
                      or args.fullq or args.probe_kl or args.gap_probe or args.tblend >= 0 or args.switch_ep or args.qknorm
                      or args.ls or args.branch_norm or args.teacher_weak or args.pool != "cls" or args.stem != "linear" or args.ffn != "gelu"), \
    "--recipe v3: none of the round-2/3 or BitDINO-ablation flags"
assert not V3 or (args.teacher in ("LF", "LT") and (args.own_teacher or not args.dual) and args.bs % 64 == 0), "--recipe v3: LF / LT, --dual only with --own_teacher, --bs a multiple of 64"
assert V3 or not (args.registers or args.rope_jitter), "--registers / --rope_jitter: --recipe v3"
assert not args.own_teacher or (args.dual and args.bits == "fp" and args.tround == "t"), "--own_teacher: --bits fp --tround t --dual"
assert args.own_teacher or not args.switch, "--switch goes with --own_teacher"
assert args.own_teacher or not (args.route or args.alt or args.own_head or args.dis_weight or args.cross or args.line or args.tq_coarse or args.seq), "--route / --alt / --own_head / --dis_weight / --cross / --line / --tq_coarse / --seq go with --own_teacher"
assert not args.line or not (args.route or args.alt or args.own_head or args.dis_weight or args.cross or args.tq_coarse or args.seq), "--line: one pass, one forward: alone, or with --fp_lora"
assert not args.seq or not (args.route or args.alt or args.qpull), "--seq: no --route, --alt, --qpull"
assert args.seq != 2 or not (args.cross or args.tq_coarse), "--seq 2: no --cross, --tq_coarse"
WS, RANK = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
LB = args.bs // WS   # images per GPU
assert not args.xnce and WS == 1 or (args.bs % WS == 0 and not V3 and not (args.crop_split or args.alt or args.line or args.seq or args.cross
    or args.dis_weight or args.tq_coarse or args.pass_views or args.twin or args.own_head or args.route or args.qpull or args.tckpt
    or args.pq or args.split or args.gap_probe)), "--xnce / several GPUs: v1, the plain one- or two-pass step"
assert not args.xnce or args.own_teacher or not args.dual and args.xkey == "fp", "--xnce: --own_teacher, or one model alone"
assert not args.xnce_fp or args.xnce and args.own_teacher and args.xkey == "t", "--xnce_fp: --own_teacher --xnce w --xkey t, each student its own precision's teacher"
assert not args.crop_split or (args.own_teacher and not V3 and args.nlocal % 2 == 0 and not (
    args.alt or args.line or args.seq or args.cross or args.dis_weight or args.tq_coarse or args.pass_views or args.low_mem or args.twin)), \
    "--crop_split: v1, --own_teacher, the plain two-pass step"
assert not args.alt or not (args.dis_weight or args.cross), "--dis_weight / --cross need both teacher forwards every step, so not --alt"
assert not args.route or not (args.qpull or args.perchan), "--route: no --qpull, no --perchan"
assert args.own_teacher or not args.fp_lora or (args.bits == "fp" and args.teacher == "LF" and not (args.tround or args.dual or args.pq or args.split or args.twin or args.tckpt)), "--fp_lora: with --own_teacher, or the full-precision-only recipe"
assert not args.twin or (args.bits == "fp" and args.teacher == "LF" and not (args.tround or args.dual or args.pq or args.split)), "--twin: --bits fp alone"
assert not args.pass_views or (args.own_teacher and not (args.dis_weight or args.cross or args.alt or args.line)), "--pass_views: --own_teacher, two passes, no --dis_weight, --cross, --alt, --line"
assert not args.low_mem or not (args.route or args.alt or args.line or args.seq or args.cross or args.dis_weight or args.tq_coarse or args.qpull or args.twin), "--low_mem: the plain one- or two-pass step"
assert not (args.init_from or args.branch) or not (args.tckpt or args.init_from and args.branch or args.twin or args.xnce), "--init_from / --branch: one of them, without --tckpt, --twin, --xnce"
assert args.stem != "hmlp" or (args.patch == 8 and not args.fullq), "--stem hmlp: patch 8, no --fullq"

torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
RUN = args.arm if RANK == 0 else f"/tmp/rank{RANK}/{args.arm}"


def stage(msg):
    """What a run is doing outside the training steps, for the dashboard; progress.json has the steps."""
    if RANK == 0:
        print(f"STAGE {time.time():.0f} {msg}", flush=True)


if WS > 1:
    import torch.distributed as dist
    dist.init_process_group("nccl")
os.makedirs(RUN, exist_ok=True)

MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


# ---------------- quantization ----------------
def ste(w, q):
    return w + (q - w).detach()


def quant_w(w, bits):
    if bits.startswith("k"):  # k-bit symmetric, per output channel absmax
        n = 2 ** (int(bits[1:]) - 1) - 1
        s = w.abs().amax(1, keepdim=True).clamp(min=1e-5) / n
        return (w / s).round().clamp(-n, n) * s
    kw = dict(dim=1, keepdim=True) if args.perchan else {}
    if bits == "t":
        s = w.abs().mean(**kw).clamp(min=1e-5)
        return (w / s).round().clamp(-1, 1) * s
    m = w.mean(**kw)
    s = (w - m).abs().mean(**kw).clamp(min=1e-5)
    return torch.where(w >= m, s, -s)


def codes(w, bits):
    kw = dict(dim=1, keepdim=True) if args.perchan else {}
    if bits == "t":
        return (w / w.abs().mean(**kw).clamp(min=1e-5)).round().clamp(-1, 1).to(torch.int8)
    return (w >= w.mean(**kw)).to(torch.int8)


def quant_a8(x):
    s = 127.0 / x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
    return (x * s).round().clamp(-128, 127) / s


class BitLinear(nn.Linear):
    """BitNet-style linear: parameter-free RMSNorm, then optional 8-bit per-token activations and low-bit weights.
    The FP control keeps the norm so it has the same architecture."""

    bits, a8, mix, pq, pq_norm = "fp", False, 0.0, 0.0, False   # --pq / --dual, --pq_norm: student only
    split, split_b = 0.0, 0   # --split f: student only; split_b = images per crop chunk (--bs)
    clip = False   # --ste_clip: student only
    line = False   # --line (student): the --pq branch forwards the point alpha of W -> Q(W), qflag only picks 8-bit activations
    lora, sw = False, False   # core.add_private: --fp_lora, --switch

    def fp_w(self):
        return self.weight + self.U @ self.V if self.lora else self.weight

    def q_w(self, bits):
        w = ste(self.weight, quant_w(self.weight, bits))
        return w * self.gain[:, None] if self.sw else w

    def forward(self, x):
        x = F.rms_norm(x, (x.shape[-1],))
        if self.a8:
            x = ste(x, quant_a8(x))
        if self.split and self.training:   # per crop chunk of split_b images: [:k] ternary (+ 8-bit activations), [k:] latent
            B, k = self.split_b, round(self.split * self.split_b)
            v = x.view(x.shape[0] // B, B, *x.shape[1:])
            xt = v[:, :k] if self.a8 else ste(v[:, :k], quant_a8(v[:, :k]))
            y = torch.cat([F.linear(xt, ste(self.weight, quant_w(self.weight, "t")), self.bias),
                           F.linear(v[:, k:], self.weight, self.bias)], 1)
            return y.flatten(0, 1)
        if self.pq and self.training:   # --pq: this step's draw (qflag) picks the rounded forward, else the latent one
            r = self.qflag
            if not self.a8:   # full-precision student: its rounded forward also has the teacher's 8-bit activations
                x = torch.where(r, ste(x, quant_a8(x)), x)
            w = self.fp_w()
            if self.pq_norm:   # --pq_norm: latent branch at ||Q(w)||_F (scale detached), so a switch changes direction, not gain
                w = w * (quant_w(w, "t").norm() / w.norm()).detach()
            if self.line:
                return F.linear(x, w + self.alpha * (self.q_w("t") - w), self.bias)
            return F.linear(x, torch.where(r, self.q_w("t"), w), torch.where(r, self.bias_t, self.bias) if self.sw else self.bias)
        if self.bits == "clip":  # teacher only (no grad): latent weights clamped to the ternary range
            s = self.weight.abs().mean().clamp(min=1e-5)
            w = self.weight.clamp(-s, s)
        elif self.bits.startswith("mix"):  # teacher only (no grad): blend of rounded and full-precision weights
            q = quant_w(self.weight, self.bits[3:])
            w = q + self.mix * (self.weight - q)
        elif self.bits == "line":   # teacher, --line: the student's point on its own segment
            w = self.fp_w()
            w = w + self.alpha * (quant_w(self.weight, "t") - w)
        elif self.clip and self.bits == "t":   # --ste_clip: forward ternary, gradient only where |w| <= s
            q = quant_w(self.weight, "t").detach()
            s = self.weight.detach().abs().mean().clamp(min=1e-5)
            w = q + (self.weight - self.weight.detach()) * (self.weight.detach().abs() <= s)
        else:
            w = self.fp_w() if self.bits == "fp" else self.q_w(self.bits)
        return F.linear(x, w, self.bias_t if self.sw and self.bits != "fp" else self.bias)


class QLinear(nn.Linear):
    """Plain linear with low-bit weights and 8-bit activations (no RMSNorm): DINO head layers in --fullq."""

    bits, a8, mix = "fp", False, 0.0

    def forward(self, x):
        if self.a8:
            x = ste(x, quant_a8(x))
        return F.linear(x, qweight(self, self.weight), self.bias)


class QConv(nn.Conv2d):
    """Patch embedding with low-bit weights in --fullq (input pixels are already 8-bit)."""

    bits, a8, mix = "fp", False, 0.0

    def forward(self, x):
        return F.conv2d(x, qweight(self, self.weight), self.bias, self.stride)


def qweight(m, w):
    """Weights a quantized module computes with: full precision, rounded (with STE), or a teacher blend."""
    if m.bits == "fp":
        return w
    if m.bits.startswith("mix"):
        q = quant_w(w, m.bits[3:])
        return q + m.mix * (w - q)
    return ste(w, quant_w(w, m.bits))


def set_bits(model, bits, a8):
    if args.own_head:
        model.tern = bits != "fp"
    for m in model.modules():
        if isinstance(m, (BitLinear, QLinear, QConv, Head, SwitchNorm)):
            m.bits, m.a8 = bits, a8


# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self, d, h, dpr, a):
        super().__init__()
        self.h, self.dpr = h, dpr
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.swiglu = a.ffn == "swiglu"
        self.qkv, self.proj = BitLinear(d, 3 * d), BitLinear(d, d)
        if self.swiglu:
            self.fc1, self.fc2, self.fc3 = BitLinear(d, 8 * d // 3), BitLinear(d, 8 * d // 3), BitLinear(8 * d // 3, d)
        else:
            self.fc1, self.fc2 = BitLinear(d, 4 * d), BitLinear(4 * d, d)
        self.n3, self.n4 = (nn.LayerNorm(d), nn.LayerNorm(d)) if a.branch_norm else (nn.Identity(), nn.Identity())
        self.qn, self.kn = (nn.LayerNorm(d // h), nn.LayerNorm(d // h)) if a.qknorm else (nn.Identity(), nn.Identity())
        self.g1 = nn.Parameter(torch.full((d,), a.ls)) if a.ls else None
        self.g2 = nn.Parameter(torch.full((d,), a.ls)) if a.ls else None

    def drop(self, x):
        if not self.training or self.dpr == 0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.dpr
        return x * keep / (1 - self.dpr)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(self.qn(q), self.kn(k), v).transpose(1, 2).reshape(B, N, D)
        y = self.n3(self.proj(a))
        x = x + self.drop(y if self.g1 is None else self.g1 * y)
        y = self.n2(x)
        y = self.n4(self.fc3(F.silu(self.fc1(y)) * self.fc2(y)) if self.swiglu else self.fc2(F.gelu(self.fc1(y))))
        return x + self.drop(y if self.g2 is None else self.g2 * y)


class ViT(nn.Module):
    def __init__(self, a, dpr):
        super().__init__()
        self.patch, self.nc = a.patch, int(a.pool == "cls")   # --pool mean: no CLS token, no CLS position
        self.embed = HMLP(a.dim) if a.stem == "hmlp" else (QConv if a.fullq else nn.Conv2d)(3, a.dim, a.patch, a.patch)
        self.g = a.gres // a.patch
        self.cls = nn.Parameter(torch.zeros(1, 1, a.dim)) if self.nc else None
        self.pos = nn.Parameter(torch.randn(1, self.nc + self.g * self.g, a.dim) * 0.02)
        self.blocks = nn.ModuleList([Block(a.dim, a.heads, dpr * i / (a.depth - 1), a) for i in range(a.depth)])
        self.norm = nn.LayerNorm(a.dim)

    def pos_for(self, g):
        if g == self.g:
            return self.pos
        grid = self.pos[:, self.nc :].reshape(1, self.g, self.g, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(g, g), mode="bicubic", align_corners=False)
        return torch.cat([self.pos[:, : self.nc], grid.flatten(2).transpose(1, 2)], 1)

    def forward(self, x):
        x = self.embed(x)
        g = x.shape[-1]
        x = x.flatten(2).transpose(1, 2)
        x = (torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) if self.nc else x) + self.pos_for(g)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)[:, 0] if self.nc else self.norm(x).mean(1)


class Head(nn.Module):
    bits, a8, mix = "fp", False, 0.0  # used only with --fullq, for the weight-normed last layer

    def __init__(self, d, out, fullq=0):
        super().__init__()
        L = QLinear if fullq else nn.Linear
        self.fullq = fullq
        self.mlp = nn.Sequential(L(d, 2048), nn.GELU(), L(2048, 2048), nn.GELU(), L(2048, 256))
        self.last = nn.utils.parametrizations.weight_norm(nn.Linear(256, out, bias=False))
        self.last.parametrizations.weight.original0.data.fill_(1)
        self.last.parametrizations.weight.original0.requires_grad = False

    def forward(self, x):
        x = F.normalize(self.mlp(x), dim=-1)
        if not self.fullq:
            return self.last(x)
        if self.a8:
            x = ste(x, quant_a8(x))
        return F.linear(x, qweight(self, self.last.weight))


class Net(nn.Module):
    tern = False   # --own_head: this forward uses head_t
    feat = False   # --xnce: also return the backbone's CLS

    def __init__(self, a, dpr):
        super().__init__()
        self.backbone, self.head = ViT(a, dpr), Head(a.dim, a.out_dim, a.fullq)

    def forward(self, x):
        z = self.backbone(x)
        o = (self.head_t if self.tern else self.head)(z)
        return (o, z) if self.feat else o


# ---------------- --recipe v3: DINOv3 (facebookresearch/dinov3 @ 6876159), names as there so param_groups.py's rules apply ----------------
class Rope3(nn.Module):
    """layers/rope_position_encoding.py RopePositionEmbedding: base, normalize_coords "separate", optional jitter; bf16 (pos_embed_rope_dtype)."""

    def __init__(self, dim, heads, jitter=0.0, base=100.0, dtype=torch.bfloat16):
        super().__init__()
        self.D, self.jitter, self.dtype = dim // heads, jitter, dtype
        self.register_buffer("periods", base ** (2 * torch.arange(self.D // 4, dtype=dtype) / (self.D // 2)), persistent=True)

    def forward(self, H, W):
        dd = dict(device=self.periods.device, dtype=self.dtype)
        coords = torch.stack(torch.meshgrid(torch.arange(0.5, H, **dd) / H, torch.arange(0.5, W, **dd) / W, indexing="ij"), -1)
        coords = 2.0 * coords.flatten(0, 1) - 1.0
        if self.training and self.jitter:
            coords = coords * torch.empty(2, **dd).uniform_(-math.log(self.jitter), math.log(self.jitter)).exp()[None, :]
        angles = (2 * math.pi * coords[:, :, None] / self.periods[None, None, :]).flatten(1, 2).tile(2)
        return torch.sin(angles), torch.cos(angles)


def rope_apply(x, sin, cos):   # layers/attention.py
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def apply_rope(q, k, sin, cos):
    """layers/attention.py SelfAttention.apply_rope: prefix tokens (CLS, registers) not rotated; in the rope's dtype."""
    dt, p = q.dtype, q.shape[-2] - sin.shape[-2]
    q, k = q.to(sin.dtype), k.to(sin.dtype)
    q = torch.cat((q[:, :, :p], rope_apply(q[:, :, p:], sin, cos)), dim=-2)
    k = torch.cat((k[:, :, :p], rope_apply(k[:, :, p:], sin, cos)), dim=-2)
    return q.to(dt), k.to(dt)


class Block3(nn.Module):
    """layers/block.py SelfAttentionBlock with BitLinear for every Linear: LayerNorm eps 1e-6, LayerScale 1e-5,
    drop path by sample subset (one residual per kept row, scaled b / kept)."""

    def __init__(self, d, h, dpr):
        super().__init__()
        self.h, self.dpr = h, dpr
        self.norm1, self.norm2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.attn = nn.ModuleDict(dict(qkv=BitLinear(d, 3 * d), proj=BitLinear(d, d)))
        self.mlp = nn.ModuleDict(dict(fc1=BitLinear(d, 4 * d), fc2=BitLinear(4 * d, d)))
        g0 = 1.0 if V3S else 1e-5   # v3s: no LayerScale (gamma fixed at 1, not trained), as v1
        self.ls1 = nn.ParameterDict(dict(gamma=nn.Parameter(torch.full((d,), g0), requires_grad=not V3S)))
        self.ls2 = nn.ParameterDict(dict(gamma=nn.Parameter(torch.full((d,), g0), requires_grad=not V3S)))

    def attention(self, x, rope):
        B, N, D = x.shape
        q, k, v = self.attn.qkv(x).reshape(B, N, 3, self.h, D // self.h).unbind(2)
        q, k = apply_rope(q.transpose(1, 2), k.transpose(1, 2), *rope)
        a = F.scaled_dot_product_attention(q, k, v.transpose(1, 2)).transpose(1, 2).reshape(B, N, D)
        return self.attn.proj(a)

    def ffn(self, x):
        return self.mlp.fc2(F.gelu(self.mlp.fc1(x)))

    def forward(self, x, rope):
        if not (self.training and self.dpr > 0):
            x = x + self.ls1.gamma * self.attention(self.norm1(x), rope)
            return x + self.ls2.gamma * self.ffn(self.norm2(x))
        b = x.shape[0]
        n = max(int(b * (1 - self.dpr)), 1)
        i1 = torch.randperm(b, device=x.device)[:n]
        x = torch.index_add(x, 0, i1, self.ls1.gamma * self.attention(self.norm1(x[i1]), rope), alpha=b / n)
        i2 = torch.randperm(b, device=x.device)[:n]
        return torch.index_add(x, 0, i2, self.ls2.gamma * self.ffn(self.norm2(x[i2])), alpha=b / n)


class ViT3(nn.Module):
    """models/vision_transformer.py DinoVisionTransformer: CLS, storage (register) tokens, mask token, RoPE, no position
    embedding, one final LayerNorm on every token. forward: the normed CLS, or all normed tokens (tokens=True)."""

    def __init__(self, a, dpr, jitter=0.0):
        super().__init__()
        self.R = a.registers
        self.patch_embed = nn.Conv2d(3, a.dim, a.patch, a.patch)   # PatchEmbed.reset_parameters = Conv2d's default init
        self.cls_token = nn.Parameter(torch.randn(1, 1, a.dim) * 0.02)
        if self.R:
            self.storage_tokens = nn.Parameter(torch.randn(1, self.R, a.dim) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, a.dim))
        self.rope_embed = Rope3(a.dim, a.heads, jitter)
        self.blocks = nn.ModuleList([Block3(a.dim, a.heads, dpr) for _ in range(a.depth)])   # drop_path_rate the same in every block
        self.norm = nn.LayerNorm(a.dim, eps=1e-6)

    def forward(self, x, masks=None, tokens=False):
        x = self.embed_tokens(x, masks)
        H = W = int(math.isqrt(x.shape[1] - 1 - self.R))
        for b in self.blocks:
            x = b(x, self.rope_embed(H, W))   # a new rope per block, as forward_features_list (a new jitter draw per block)
        x = self.norm(x)
        return x if tokens else x[:, 0]

    def embed_tokens(self, x, masks):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
        pre = [self.cls_token.expand(x.shape[0], -1, -1)] + ([self.storage_tokens.expand(x.shape[0], -1, -1)] if self.R else [])
        return torch.cat(pre + [x], 1)


class DINOHead3(nn.Module):
    """layers/dino_head.py DINOHead, nlayers 3: no weight norm, L2 normalization before the last layer."""

    def __init__(self, d, out):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 256))
        self.last_layer = nn.Linear(256, out, bias=False)

    def forward(self, x):
        x = self.mlp(x)
        return self.last_layer(F.normalize(x, dim=-1, p=2, eps=1e-6 if x.dtype == torch.float16 else 1e-12))


class Net3(nn.Module):
    """Student or teacher (ssl_meta_arch.py: backbone, dino_head, ibot_head). forward(x): DINO head on the CLS (local crops,
    evaluation); forward(x, masks, idx): (pre-head CLS, DINO head on it, iBOT head on the patches at flat indices idx)."""

    def __init__(self, a, dpr, jitter=0.0):
        super().__init__()
        self.backbone = ViT3(a, dpr, jitter)
        self.dino_head, self.ibot_head = DINOHead3(a.dim, a.out_dim), DINOHead3(a.dim, a.out_dim)

    def forward(self, x, masks=None, idx=None):
        t = self.backbone(x, masks, tokens=True)
        if idx is None:
            return self.dino_head(t[:, 0])
        return t[:, 0], self.dino_head(t[:, 0]), self.ibot_head(t[:, 1 + self.backbone.R :].flatten(0, 1)[idx])


def init(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


# ---------------- GPU augmentation ----------------
def rrc(x, out, smin, smax, mode="bilinear"):
    # torchvision RandomResizedCrop semantics: redraw (area, ratio) pairs that don't fit, up to 10 tries
    B = x.shape[0]
    w = torch.ones(B, device=dev)
    h = torch.ones(B, device=dev)
    todo = torch.ones(B, dtype=torch.bool, device=dev)
    for _ in range(10):
        area = torch.empty(B, device=dev).uniform_(smin, smax)
        r = torch.empty(B, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)).exp()
        cw, ch = (area * r).sqrt(), (area / r).sqrt()
        ok = todo & (cw <= 1) & (ch <= 1)
        w, h = torch.where(ok, cw, w), torch.where(ok, ch, h)
        todo &= ~ok
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = w * flip, cx, h, cy
    grid = F.affine_grid(theta, (B, 3, out, out), align_corners=False)
    y = F.grid_sample(x, grid, mode=mode, padding_mode="reflection", align_corners=False)
    return y if mode == "bilinear" else y.clamp(0, 1)   # bicubic (v3) overshoots; torchvision's uint8 output saturates


def gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)


def jitter(x, p=0.8):
    B = x.shape[0]
    on = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    u = lambda lo, hi: torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)
    y = x * u(0.6, 1.4)
    m = gray(y).mean((1, 2, 3), keepdim=True)
    y = (y - m) * u(0.6, 1.4) + m
    g = gray(y)
    y = ((y - g) * u(0.8, 1.2) + g).clamp(0, 1)
    y = on * y + (1 - on) * x
    gon = (torch.rand(B, 1, 1, 1, device=dev) < 0.2).float()
    return gon * gray(y) + (1 - gon) * y


def blur(x, p, k=0, scale=0.0):
    B, C, H, W = x.shape
    k = k or 2 * (H // 20) + 1
    sigma = torch.empty(B, device=dev).uniform_(0.1, 2.0)
    sigma = sigma * scale if scale else sigma * H / 224 * 2
    t = torch.arange(k, device=dev) - k // 2
    ker = torch.exp(-(t[None] ** 2) / (2 * sigma[:, None] ** 2))
    ker = (ker / ker.sum(1, keepdim=True)).repeat_interleave(C, 0)
    y = x.reshape(1, B * C, H, W)
    y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode="reflect"), ker[:, None, None, :], groups=B * C)
    y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), ker[:, None, :, None], groups=B * C)
    on = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    return on * y.reshape(B, C, H, W) + (1 - on) * x


def solarize(x, p, th=0.5):
    on = (torch.rand(x.shape[0], 1, 1, 1, device=dev) < p).float()
    return on * torch.where(x >= th, 1 - x, x) + (1 - on) * x


norm = lambda x: (x - MEAN) / STD


def multicrop(u8):
    """Global crops, local crops, the teacher's global crops (the same tensor unless --teacher_weak)."""
    x = u8.float() / 255
    r1 = rrc(x, args.gres, args.gmin, 1.0)
    g1 = norm(blur(jitter(r1), 1.0))
    r2 = rrc(x, args.gres, args.gmin, 1.0)
    g2 = norm(solarize(blur(jitter(r2), 0.1), 0.2))
    loc = torch.cat([rrc(x, args.lres, 0.05, args.lmax) for _ in range(args.nlocal)])
    g = torch.cat([g1, g2])
    return g, norm(blur(jitter(loc), 0.5)), norm(torch.cat([r1, r2])) if args.teacher_weak else g


gray3 = lambda x: (0.2989 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)   # torchvision rgb_to_grayscale


def rgb2hsv(img):   # torchvision.transforms._functional_tensor._rgb2hsv
    r, g, b = img.unbind(dim=-3)
    maxc, minc = img.max(dim=-3).values, img.min(dim=-3).values
    eqc = maxc == minc
    cr = maxc - minc
    ones = torch.ones_like(maxc)
    s = cr / torch.where(eqc, ones, maxc)
    crd = torch.where(eqc, ones, cr)
    rc, gc, bc = (maxc - r) / crd, (maxc - g) / crd, (maxc - b) / crd
    h = (maxc == r) * (bc - gc) + ((maxc == g) & (maxc != r)) * (2.0 + rc - bc) + ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
    return torch.stack((torch.fmod(h / 6.0 + 1.0, 1.0), s, maxc), dim=-3)


def hsv2rgb(img):   # torchvision.transforms._functional_tensor._hsv2rgb
    h, s, v = img.unbind(dim=-3)
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = i.to(torch.int32) % 6
    p, q, t = ((v * (1.0 - s)).clamp(0, 1), (v * (1.0 - s * f)).clamp(0, 1), (v * (1.0 - s * (1.0 - f))).clamp(0, 1))
    mask = (i.unsqueeze(-3) == torch.arange(6, device=i.device).view(-1, 1, 1)).to(img.dtype)
    a4 = torch.stack((torch.stack((v, q, p, p, t, v), -3), torch.stack((t, v, v, q, p, p), -3), torch.stack((p, p, t, v, v, q), -3)), -4)
    return torch.einsum("...ijk, ...xijk -> ...xjk", mask, a4)


def jitter3(x):
    """v3, augmentations.py color_jittering: RandomApply(ColorJitter(0.4, 0.4, 0.2, 0.1), p 0.8) with torchvision's float-tensor ops
    (clamp after each, a new order per image), then RandomGrayscale(0.2)."""
    B = x.shape[0]
    u = lambda lo, hi: torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)
    fb, fc, fs, fh = u(0.6, 1.4), u(0.6, 1.4), u(0.8, 1.2), u(-0.1, 0.1)
    order, rows = torch.rand(B, 4, device=dev).argsort(1), torch.arange(B, device=dev)
    y = x
    for j in range(4):
        hsv = rgb2hsv(y)
        ops = [(fb * y).clamp(0, 1), (fc * y + (1 - fc) * gray3(y).mean((1, 2, 3), keepdim=True)).clamp(0, 1),
               (fs * y + (1 - fs) * gray3(y)).clamp(0, 1), hsv2rgb(torch.stack(((hsv[:, 0] + fh[:, 0]) % 1.0, hsv[:, 1], hsv[:, 2]), 1))]
        y = torch.stack(ops)[order[:, j], rows]
    y = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.8, y, x)
    return torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.2, gray3(y), y)


def blur3(x, p, ref):
    """v3, transforms.py GaussianBlur: kernel 9, sigma U(0.1, 2) at ref px (224 global, 96 local), both scaled to our crop size."""
    r = x.shape[-1] / ref
    return blur(x, p, 2 * max(1, round(4 * r)) + 1, r)


def multicrop3(u8):
    """v3, augmentations.py DataAugmentationDINO: bicubic random resized crops with flip, 2 global (gmin-1), nlocal local (0.05-lmax).
    Blur probabilities as the code runs them: GaussianBlur(p) wraps RandomApply(p=1 - p), so global 1 never (p=1.0), global 2
    0.9 (p=0.1), local 0.5. Solarize: global 2, p 0.2, threshold 128 / 255. Returns (global crops, local crops)."""
    x = u8.float() / 255
    g1 = norm(jitter3(rrc(x, args.gres, args.gmin, 1.0, "bicubic")))
    g2 = norm(solarize(blur3(jitter3(rrc(x, args.gres, args.gmin, 1.0, "bicubic")), 0.9, 224), 0.2, 128 / 255))
    loc = torch.cat([rrc(x, args.lres, 0.05, args.lmax, "bicubic") for _ in range(args.nlocal)])
    return torch.cat([g1, g2]), norm(blur3(jitter3(loc), 0.5, 96))


def center(u8):
    x = u8.float() / 255
    c = (x.shape[-1] - int(x.shape[-1] * 0.9)) // 2
    x = x[..., c : x.shape[-1] - c, c : x.shape[-1] - c]
    return norm(F.interpolate(x, size=(args.gres, args.gres), mode="bilinear", antialias=True, align_corners=False))


# ---------------- data ----------------
from core import HMLP, SwitchNorm, add_private, band_share, cell_log, cell_scale, load_data, lora_rel, routed_backward, set_line  # strict split: training images identical to validation images are dropped, then asserted

stage("loading the images")
Xtr, Ytr, Xva, Yva, ndup = load_data(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
N = Xtr.shape[0]
IPE = N // args.bs
TOTAL = IPE * args.epochs

# ---------------- models ----------------
stage("building the models")
# v3: drop path 0.1 (our ViT-S DINO rate; the IN-1k config's 0.3 is for ViT-L), the same in every block as in DINOv3
student = (Net3(args, 0.1, args.rope_jitter) if V3 else Net(args, 0.1)).to(dev)
student.apply(init)
teacher = (Net3(args, 0.0) if V3 else Net(args, 0.0)).to(dev)
if args.own_head:   # no RNG drawn: the stream stays the bar's
    student.head_t, teacher.head_t = copy.deepcopy(student.head), copy.deepcopy(teacher.head)
if args.xnce:
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(args.seed + 6)
        student.xhead, teacher.xhead = (nn.Sequential(nn.Linear(args.dim, 2048), nn.GELU(), nn.Linear(2048, args.dim)).to(dev) for _ in range(2))
    student.feat = True
if args.fp_lora or args.switch:   # own generator: the run's RNG stream is unchanged
    for n in (student, teacher):
        add_private(n.backbone, BitLinear, args.fp_lora, args.switch, torch.Generator(dev).manual_seed(args.seed + 4))
teacher.load_state_dict(student.state_dict())
for q in teacher.parameters():
    q.requires_grad = False
# teachers of a quantized student share its A8 activations, so arms differ only in teacher weight precision
QUANTIZED = args.bits != "fp"
set_bits(student, args.bits, QUANTIZED)
TMODE = {"LT": args.bits, "LK": f"k{args.tbits}", "LC": "clip"}.get(args.teacher, "fp") if QUANTIZED else "fp"
if QUANTIZED and args.tblend >= 0:
    TMODE = "mix" + args.bits
set_bits(teacher, TMODE, QUANTIZED)
if not QUANTIZED and args.tround:  # reverse arm: full-precision student, rounded teacher (the teacher is the low-bit model)
    TMODE = args.tround
    set_bits(teacher, TMODE, True)
if args.own_teacher:   # the default forward is the full-precision one; tern_teacher makes the ternary forward
    TMODE = "fp"
    set_bits(teacher, "fp", False)
for m in teacher.modules():
    if isinstance(m, (BitLinear, QLinear, QConv, Head)):
        m.mix = max(args.tblend, 0.0)
if args.tckpt:  # frozen full-precision teacher: its own weights, full-precision weights and activations
    teacher.load_state_dict(torch.load(args.tckpt, map_location=dev)["teacher"])
    TMODE = "fp"
    set_bits(teacher, "fp", False)
assert args.tckpt or not args.init_tckpt, "--init_tckpt needs --tckpt"
if args.init_tckpt:   # the usual recipe for low-bit transformers; same RNG stream as the random start
    student.load_state_dict(teacher.state_dict())
    print("student starts from the teacher's weights", flush=True)
if args.init_from:   # same RNG stream as the random start
    teacher.load_state_dict(torch.load(args.init_from, map_location=dev)["teacher"])
    student.load_state_dict(teacher.state_dict())
    print("student and teacher start from", args.init_from, flush=True)

if args.twin:   # the separate ternary network, before the student's flags are set
    student_t, teacher_t = copy.deepcopy(student), copy.deepcopy(teacher)
    set_bits(student_t, "t", True)
    set_bits(teacher_t, "t", True)

QUANT = {n for n, m in student.named_modules() if isinstance(m, (BitLinear, QLinear, QConv))}
QW = [n + ".weight" for n in QUANT]
QMODS = [m for m in student.modules() if isinstance(m, (BitLinear, SwitchNorm))]
RMODS = [m for m in student.backbone.modules() if isinstance(m, BitLinear)]   # --route, --line
ONE = args.alt or args.line   # one pass per step
S0 = cell_scale(RMODS)   # before resume: s at init
if args.line:   # the student only; the teacher's segment forward is bits "line"
    LMODS = RMODS + [m for m in teacher.backbone.modules() if isinstance(m, BitLinear)]
    for m in LMODS:
        m.register_buffer("alpha", torch.zeros((), device=dev), persistent=False)
    for m in RMODS:
        m.line = True
    line_gen = torch.Generator().manual_seed(args.seed + 5)
    lf = lt = None   # the endpoints' last losses, for the logs
assert not (args.pq and args.dual) and (args.pq or args.dual or not args.pq_norm), "--pq xor --dual; --pq_norm needs one"
if args.pq or args.dual or args.gap_probe:   # student only; --pq flags redrawn every step from their own generator, so crops match
    assert args.bits in ("t", "fp") and not args.fullq, "--pq / --dual: ternary or full-precision student, no --fullq"
    for m in QMODS:
        m.pq, m.pq_norm = args.pq or 1.0, bool(args.pq_norm)
        m.register_buffer("qflag", torch.zeros((), dtype=torch.bool, device=dev), persistent=False)
    pq_gen = torch.Generator(dev).manual_seed(args.seed + 2)
QON, QOFF = torch.ones((), dtype=torch.bool, device=dev), torch.zeros((), dtype=torch.bool, device=dev)
if args.ste_clip:   # student only
    assert args.bits == "t" and not (args.pq or args.dual or args.split or args.perchan), "--ste_clip: ternary student alone"
    for m in QMODS:
        m.clip = True
if args.split:   # student only, after the teacher copy
    assert args.bits in ("t", "fp") and not (args.pq or args.dual or args.fullq), "--split: t or fp student, no --pq/--dual/--fullq"
    for m in QMODS:
        m.split, m.split_b = args.split, args.bs


def set_qflags(rounded):
    """--dual: every student BitLinear rounded or latent for the next forward. Swaps the flag tensor rather than
    writing into it, so the first pass's saved flags are intact at backward."""
    for m in QMODS:
        m.qflag = QON if rounded else QOFF
    if args.own_head:
        student.tern = rounded
if QUANTIZED and args.teacher == "SF":  # SF averages Q(w), so it must also start from Q(w0)
    with torch.no_grad():
        sp = dict(student.named_parameters())
        for n, tq in teacher.named_parameters():
            if n in QW:
                tq.copy_(quant_w(sp[n], args.bits))


def adamw(net):
    named = [(n, q) for n, q in net.named_parameters() if q.requires_grad]
    QD = set(QW) | {n for n, q in named if n.endswith((".U", ".V"))}
    return torch.optim.AdamW([
        {"params": [q for n, q in named if q.ndim > 1 and n not in QD]},
        {"params": [q for n, q in named if n in QD], "weight_decay": args.qwd},
        {"params": [q for n, q in named if q.ndim <= 1], "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.999))


def groups3(net):
    """v3, train/param_groups.py get_params_groups_with_decay_fsdp on each of backbone, dino_head, ibot_head (names relative to
    the submodule, as there): rows (name, param, lr_mult, wd_mult, is_last_layer, qwd). lr_mult: layer-wise decay 0.9 (tokens and
    patch embedding layer 0, block i layer i + 1, the rest and the heads the top), patch embedding x 0.2. wd_mult 0 for biases,
    norms, gamma. qwd: our constant --qwd replaces the scheduled decay on the encoder BitLinear latent weights and U, V (study)."""
    rows = []
    for sub in (net.backbone, net.dino_head, net.ibot_head):
        nb = len(sub.blocks) if hasattr(sub, "blocks") else 0
        qd = {id(q) for m in sub.modules() if isinstance(m, BitLinear) for n, q in m.named_parameters() if n in ("weight", "U", "V")}
        for n, q in sub.named_parameters():
            if not q.requires_grad:
                continue
            lid = nb + 1
            if nb and any(k in n for k in ("pos_embed", "patch_embed", "mask_token", "cls_token", "storage_tokens")):
                lid = 0
            elif nb and "blocks." in n:
                lid = int(n[n.find("blocks.") :].split(".")[1]) + 1
            lm = 1.0 if V3S else 0.9 ** (nb + 1 - lid) * (0.2 if "patch_embed" in n else 1.0)
            if n.endswith((".U", ".V")):   # --uv_lr: under v3's x4 lr the rank-48 term grew past ||W|| (dinov3/IMPL.md)
                lm *= args.uv_lr
            wm = 0.0 if n.endswith("bias") or "norm" in n or "gamma" in n or "fourier_w" in n else 1.0
            rows.append((n, q, lm, wm, "last_layer" in n, id(q) in qd))
    return rows


def adamw3(net):
    """AdamW (0.9, 0.999), one group per (lr_mult, wd_mult, is_last_layer, qwd), as fuse_params_groups."""
    g = {}
    for n, q, lm, wm, last, qw in groups3(net):
        g.setdefault((lm, wm, last, qw), dict(params=[], lr_mult=lm, wd_mult=wm, last=last, qwd=qw))["params"].append(q)
    return torch.optim.AdamW(list(g.values()), lr=0.0, betas=(0.9, 0.999))


opt = adamw3(student) if V3 else adamw(student)
centerv = torch.zeros(1, args.out_dim, device=dev)
centerq = centerv   # --own_teacher: the center of the teacher's ternary forward
sfwd, tfwd = student, teacher
if args.compile:
    sfwd, tfwd = torch.compile(student, dynamic=False), torch.compile(teacher, dynamic=False)
if args.twin:
    opt_t, sfwd_t = adamw(student_t), torch.compile(student_t, dynamic=False) if args.compile else student_t


def tern_teacher(x):
    """--own_teacher: the teacher's ternary forward, 8-bit activations; --line: its point at alpha >= 0.5."""
    set_bits(teacher, "line" if args.line else args.tround, True)
    o = tfwd(x)
    set_bits(teacher, TMODE, False)
    return (o[0].float(), o[1]) if teacher.feat else o.float()


def cos_sched(step, base, final, warm=0, wstart=0.0):
    if step < warm:
        return wstart + (base - wstart) * step / warm
    t = (step - warm) / max(1, TOTAL - warm)
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * t))


def teacher_temp(ep):
    return args.tt0 + (args.tt1 - args.tt0) * min(1.0, ep / (0.3 * args.epochs))


@torch.no_grad()
def ema_update(m, s=student, t=teacher):
    sp = dict(s.named_parameters())
    for n, tq in t.named_parameters():
        src = sp[n].detach()
        if args.bits != "fp" and args.teacher == "SF" and n in QW:
            src = quant_w(src, args.bits)
        tq.mul_(m).add_(src, alpha=1 - m)


@torch.no_grad()
def snapshot_codes(model):
    return {n: codes(q, args.tround or args.bits) for n, q in model.named_parameters() if n in QW}


def flip_rate(a, b):
    ch = sum((a[n] != b[n]).sum().item() for n in a)
    return ch / sum(v.numel() for v in a.values())


# ---------------- eval ----------------
@torch.no_grad()
def feats(model, X):
    model.eval()
    out = []
    for i in range(0, X.shape[0], 1024):
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model.backbone(center(X[i : i + 1024])).float())
    model.train()
    return torch.cat(out)


@torch.no_grad()
def knn(ftr, fva, k=20, T=0.07):
    ftr, fva = F.normalize(ftr, dim=1), F.normalize(fva, dim=1)
    correct = 0
    for i in range(0, fva.shape[0], 500):
        sim, idx = (fva[i : i + 500] @ ftr.T).topk(k, dim=1)
        w = (sim / T).exp()
        votes = torch.zeros(sim.shape[0], 100, device=dev).scatter_add_(1, Ytr[idx], w)
        correct += (votes.argmax(1) == Yva[i : i + 500]).sum().item()
    return 100 * correct / fva.shape[0]


def rankme(f):
    s = torch.linalg.svdvals(f.float())
    pr = s / s.sum() + 1e-7
    return torch.exp(-(pr * pr.log()).sum()).item()


def linear_probe(ftr, fva, epochs=50):
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fva = (ftr - mu) / sd, (fva - mu) / sd
    clf = nn.Linear(ftr.shape[1], 100).to(dev)
    o = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, epochs * (ftr.shape[0] // 1024))
    for _ in range(epochs):
        perm = torch.randperm(ftr.shape[0], device=dev)
        for i in range(0, ftr.shape[0] - 1023, 1024):
            j = perm[i : i + 1024]
            loss = F.cross_entropy(clf(ftr[j]), Ytr[j])
            o.zero_grad(set_to_none=True)
            loss.backward()
            o.step()
            sch.step()
    with torch.no_grad():
        linear_probe.hits = clf(fva).argmax(1) == Yva   # per image, for paired differences (monitor_probe.py)
        return 100 * linear_probe.hits.float().mean().item()


def evaluate(final=False):
    r = {}
    for name, m in [("s", student), ("t", teacher)]:
        ftr, fva = feats(m, Xtr), feats(m, Xva)
        r[f"knn_{name}"] = knn(ftr, fva)
        r[f"rankme_{name}"] = rankme(fva)
        if final:
            r[f"lin_{name}"] = linear_probe(ftr, fva)
    if args.twin:   # the separate ternary network
        for name, m in [("sq", student_t), ("tq", teacher_t)]:
            ftr, fva = feats(m, Xtr), feats(m, Xva)
            r[f"knn_{name}"], r[f"rankme_{name}"] = knn(ftr, fva), rankme(fva)
            if final:
                r[f"lin_{name}"] = linear_probe(ftr, fva)
        return r
    if not args.tckpt:   # the ternary model you would publish: the teacher's averaged weights rounded, A8 (eval only)
        QB = args.bits if QUANTIZED else (args.tround or "t")
        if TMODE == QB:
            r["knn_tq"], r["rankme_tq"] = r["knn_t"], r["rankme_t"]
        else:
            a8 = next(m for m in teacher.backbone.modules() if isinstance(m, BitLinear)).a8   # Block or Block3 (v3)
            set_bits(teacher, QB, True)
            ftr, fva = feats(teacher, Xtr), feats(teacher, Xva)
            set_bits(teacher, TMODE, a8)
            r["knn_tq"], r["rankme_tq"] = knn(ftr, fva), rankme(fva)
    if not QUANTIZED:   # full-precision student: its own weights rounded, A8 (eval only)
        set_bits(student, args.tround or "t", True)
        ftr, fva = feats(student, Xtr), feats(student, Xva)
        set_bits(student, "fp", False)
        r["knn_sq"] = knn(ftr, fva)
    if QUANTIZED and TMODE != args.bits and not args.tckpt:
        r["kl_tq"] = teacher_quant_kl()
    if (QUANTIZED or args.tround) and not args.tckpt:
        r.update(teacher_mismatch())
    return r


@torch.no_grad()
def teacher_mismatch():
    """tmis_cos / tmis_norm, as in bitssl's train.py: teacher head outputs on 2000 val images with its latent weights
    vs its rounded weights (both with 8-bit activations), cosine and norm ratio latent / rounded."""
    teacher.eval()
    x = center(Xva[:2000])
    with torch.autocast("cuda", torch.bfloat16):
        set_bits(teacher, "fp", True)
        lat = teacher(x).float()
        set_bits(teacher, args.bits if QUANTIZED else args.tround, True)
        teacher.tern = False   # --own_head: one head for both, so tmis_cos reads the encoders as in the runs without it
        rnd = teacher(x).float()
        set_bits(teacher, TMODE, not args.own_teacher)
    teacher.train()
    return dict(tmis_cos=F.cosine_similarity(lat, rnd, dim=-1).mean().item(),
                tmis_norm=(lat.norm(dim=-1) / rnd.norm(dim=-1).clamp_min(1e-6)).mean().item())


@torch.no_grad()
def teacher_quant_kl():
    """KL(teacher || teacher with its weights quantized) on val crops: how far the FP-weight teacher's function
    is from any network the student could represent. Separates a precision effect from a function mismatch."""
    teacher.eval()
    x = center(Xva[:2000])
    with torch.autocast("cuda", torch.bfloat16):
        p = F.log_softmax((teacher(x).float() - centerv) / 0.07, -1)
        set_bits(teacher, args.bits, True)
        q = F.log_softmax((teacher(x).float() - centerv) / 0.07, -1)
        set_bits(teacher, TMODE, True)
    teacher.train()
    return (p.exp() * (p - q)).sum(-1).mean().item()


# ---------------- v3 losses and masks (ssl_meta_arch.py compute_losses, loss/*.py, data/masking.py, data/collate.py) ----------------
def sinkhorn(t, temp, n_iterations=3):
    """DINOLoss.sinkhorn_knopp_teacher / SinkhornKnoppTeacher, one process: rows = samples (iBOT: masked patches)."""
    Q = torch.exp(t.float() / temp).t()   # out of place (same math) so torch.compile can fuse it
    K, B = Q.shape
    Q = Q / Q.sum()
    for _ in range(n_iterations):
        Q = Q / Q.sum(dim=1, keepdim=True) / K
        Q = Q / Q.sum(dim=0, keepdim=True) / B
    return (Q * B).t()


def dino_ce(s, t, ignore_diagonal=False):
    """DINOLoss.forward: s [student crops, B, K] logits, t [teacher crops, B, K] probabilities, student temperature 0.1."""
    S, B, _ = s.shape
    T = t.shape[0]
    s = F.log_softmax(s.float() / 0.1, dim=-1)
    if not ignore_diagonal:
        return -torch.einsum("s b k, t b k -> ", s, t) / (B * S * T)
    l = -torch.einsum("s b k, t b k -> s t", s, t)
    m = min(S, T)
    off = ~torch.eye(S, T, dtype=torch.bool, device=l.device)   # = diagonal_scatter(l, zeros); compiles (no aliased write)
    return torch.where(off, l, 0.0).sum() / (B * S * T - B * m)


def ibot_ce(s, t, masks, mw):
    """iBOTPatchLoss.forward_masked: masked patches only, each sample's patches weighted 1 / its count, sum / all global crops."""
    return -(torch.sum(t.float() * F.log_softmax(s.float() / 0.1, dim=-1), dim=-1) * mw).sum() / masks.shape[0]


if args.compile:   # the 65536-wide loss ops: 3-5x faster fused (review, 2026-12-16)
    sinkhorn, dino_ce, ibot_ce = torch.compile(sinkhorn), torch.compile(dino_ce), torch.compile(ibot_ce)


def koleo(x, eps=1e-8):
    """KoLeoLoss (non-distributed): -mean log distance to the nearest neighbour of the L2-normalized rows, in float32."""
    x = F.normalize(x.float(), eps=eps, p=2, dim=-1)
    with torch.no_grad():
        dots = x @ x.t()
        dots.view(-1)[:: x.shape[0] + 1].fill_(-1)
        idx = dots.max(dim=1).indices
    return -torch.log(F.pairwise_distance(x, x[idx], 2, eps=eps) + eps).mean()


KOLEO_GROUP = 64   # the IN-1k run's per-GPU batch (2048 on 32 GPUs, koleo_loss_distributed false): KoLeo sees 64 images at a time


def losses3(td, ti=None, cls=None, gd=None, gi=None, ld=None, masks=None, mw=None):
    """SSLMetaArch.compute_losses (no gram, no local reweighting): returns (weighted sum, terms) over the terms whose inputs
    are given, so --low_mem can take the global and local crops apart. td [2, B, K] Sinkhorn-Knopp DINO targets, ti [n masked, K]
    iBOT targets; cls [2B, D] student pre-head global CLS; gd [2B, K], gi [n masked, K], ld [nlocal B, K] student logits."""
    B, r = td.shape[1], {}
    gt, lt = 2 * (2 - 1), 2 * args.nlocal   # global_ignore_diagonal
    w = dict(dino_local=lt / (gt + lt), dino_global=gt / (gt + lt), koleo=0.1 * 2, ibot=1.0)   # koleo weight x koleo_scale
    if ld is not None:
        r["dino_local"] = dino_ce(ld.unflatten(0, (-1, B)), td)
    if gd is not None:
        r["dino_global"] = dino_ce(gd.unflatten(0, (2, B)), td, ignore_diagonal=True)
        r["koleo"] = sum(koleo(c) for c in cls.split(KOLEO_GROUP)) / (cls.shape[0] // KOLEO_GROUP)
        r["ibot"] = ibot_ce(gi, ti, masks, mw)
    return sum(w[k] * v for k, v in r.items()), r


class MaskingGenerator:
    """data/masking.py, verbatim logic (python random + numpy)."""

    def __init__(self, input_size, num_masking_patches=None, min_num_patches=4, max_num_patches=None, min_aspect=0.3, max_aspect=None):
        self.height, self.width = input_size
        self.num_patches = self.height * self.width
        self.num_masking_patches = num_masking_patches
        self.min_num_patches = min_num_patches
        self.max_num_patches = num_masking_patches if max_num_patches is None else max_num_patches
        max_aspect = max_aspect or 1 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

    def _mask(self, mask, max_mask_patches):
        delta = 0
        for _ in range(10):
            target_area = random.uniform(self.min_num_patches, max_mask_patches)
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w < self.width and h < self.height:
                top = random.randint(0, self.height - h)
                left = random.randint(0, self.width - w)
                num_masked = mask[top : top + h, left : left + w].sum()
                if 0 < h * w - num_masked <= max_mask_patches:
                    for i in range(top, top + h):
                        for j in range(left, left + w):
                            if mask[i, j] == 0:
                                mask[i, j] = 1
                                delta += 1
                if delta > 0:
                    break
        return delta

    def __call__(self, num_masking_patches=0):
        mask = np.zeros(shape=(self.height, self.width), dtype=bool)
        mask_count = 0
        while mask_count < num_masking_patches:
            max_mask_patches = min(num_masking_patches - mask_count, self.max_num_patches)
            delta = self._mask(mask, max_mask_patches)
            if delta == 0:
                break
            mask_count += delta
        m2 = mask.flatten()
        m2[np.random.choice(np.where(~m2)[0], size=num_masking_patches - m2.sum(), replace=False)] = True
        return m2.reshape(mask.shape)


G3 = args.gres // args.patch
MASKGEN = MaskingGenerator((G3, G3), max_num_patches=0.5 * args.gres // args.patch * args.gres // args.patch)   # train.py's expression
N_MASKED = [int(G3 * G3 * pm) for pm in torch.linspace(0.1, 0.5, args.bs + 1)[1:]]   # collate: int(B * 0.5) samples, B = 2 * bs


def collate_masks(step):
    """collate_data_and_cast's masks for one batch of 2 * bs global crops (crop 1 of every image, then crop 2), seeded by the
    step so a resumed run draws the same: half the crops get int(N * linspace(0.1, 0.5)[i + 1]) patches, the rest none, shuffled."""
    random.seed(args.seed * 10**7 + step)
    np.random.seed((args.seed * 10**7 + step) % 2**32)
    masks = [MASKGEN(n) for n in N_MASKED] + [MASKGEN(0) for _ in range(2 * args.bs - len(N_MASKED))]
    random.shuffle(masks)
    return np.stack(masks).reshape(2 * args.bs, -1)


# ---------------- resume ----------------
CK = f"{RUN}/ckpt.pt"
start_ep = 0
if not os.path.exists(CK) and args.tckpt:
    centerv = torch.load(args.tckpt, map_location=dev)["center"]
NEW = not os.path.exists(CK)
if not NEW or args.branch:
    ck = torch.load(args.branch if NEW else CK, map_location=dev)
    if NEW:   # the switch: from here on the student learns from its own running average
        ck["teacher"] = ck["student"]
    student.load_state_dict(ck["student"])
    teacher.load_state_dict(ck["teacher"])
    opt.load_state_dict(ck["opt"])
    centerv = ck["center"]
    centerq = ck.get("centerq", centerv)
    if args.twin:
        student_t.load_state_dict(ck["student_t"])
        teacher_t.load_state_dict(ck["teacher_t"])
        opt_t.load_state_dict(ck["opt_t"])
    start_ep = ck["epoch"] + 1
    torch.set_rng_state(ck["rng"].cpu())  # map_location moved these to the GPU; RNG states must be CPU byte tensors
    torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
    print(f"branched from {args.branch} at epoch" if NEW else "resumed at epoch", start_ep, flush=True)
assert WS == 1 or start_ep == 0, "several GPUs: no resume"
if WS > 1:
    for q in (*student.parameters(), *teacher.parameters()):
        dist.broadcast(q.data, 0)
if NEW:
    with open(f"{RUN}/args.json", "w") as f:
        json.dump(dict(vars(args), train_dropped_dups=ndup), f, indent=1)
logf = open(f"{RUN}/log.jsonl", "a")


def log(d):
    print(json.dumps(d), flush=True)
    logf.write(json.dumps(d) + "\n")
    logf.flush()


if start_ep == 0 and not args.skip0:
    log(dict(ep=-1, **evaluate()))


def dino_loss(so, tp, w=1.0):
    sl = F.log_softmax(so / 0.1, dim=-1).chunk(so.shape[0] // LB)
    loss, n = 0.0, 0
    for ti, t in enumerate(tp):
        for si, s in enumerate(sl, 2 + args.nlocal - len(sl)):   # --tq_coarse: so holds the local crops alone
            if si == ti:
                continue
            loss = loss + ((-t * s).sum(-1) * w).mean()
            n += 1
    return loss / n, sl


def mine(x):
    """Several GPUs: this rank's images of every crop view."""
    return x if WS == 1 else x.view(-1, args.bs, *x.shape[1:])[:, RANK * LB : (RANK + 1) * LB].flatten(0, 1)


def mean_over_ranks(x):
    if WS > 1:
        dist.all_reduce(x)
        x /= WS
    return x


def sync_grads():
    g = [q.grad for q in student.parameters() if q.grad is not None]
    flat = mean_over_ranks(torch.cat([x.reshape(-1) for x in g]))
    for x, y in zip(g, flat.split([x.numel() for x in g])):
        x.copy_(y.view_as(x))


def cross_nce(zs, zt):
    """--xnce: zs, zt = CLS of the two global crops, ternary student and full-precision teacher."""
    q = F.normalize(student.xhead(zs.float()), dim=-1).chunk(2)
    ks = []
    for k in zt.float().chunk(2):
        if WS > 1:
            o = [torch.empty_like(k) for _ in range(WS)]
            dist.all_gather(o, k.contiguous())
            k = torch.cat(o)
        ks.append(F.normalize(k - k.mean(0), dim=-1))
    y = torch.arange(LB, device=dev) + RANK * LB
    return sum(F.cross_entropy(q[i] @ ks[1 - i].T / 0.2, y) for i in (0, 1)) / 2


def half_pass(glob, loc, tp, i):
    """--crop_split: dino_loss of one pass on global crop i and the i-th half of the local crops. Returns the loss and global crop i's
    log-probs, twice (the logs read index 1)."""
    h = args.nlocal // 2
    with torch.autocast("cuda", torch.bfloat16):
        o = torch.cat([sfwd(glob.chunk(2)[i]), sfwd(loc.chunk(2)[i])]).float()
    sl = F.log_softmax(o / 0.1, dim=-1).chunk(1 + h)
    loss = (-tp[1 - i] * sl[0]).sum(-1).mean() + sum((-t * x).sum(-1).mean() for t in tp for x in sl[1:])
    return loss / (1 + 2 * h), [sl[0], sl[0]]


def low_mem_pass(glob, loc, tp, scale, zt=None):
    """--low_mem: dino_loss on student crops of one pass against targets tp, backward on the global crops, then on the local ones;
    scale is the pass's weight. zt (--xnce): the keys of this pass's contrastive loss. Returns the pass's loss, the global crops'
    log-probs and the contrastive loss."""
    n = 2 * (2 + args.nlocal) - 2
    with torch.autocast("cuda", torch.bfloat16):
        g = sfwd(glob)
    g, zs = g if args.xnce else (g, None)
    g, lx = g.float(), None
    sl = F.log_softmax(g / 0.1, dim=-1).chunk(2)
    lg = sum((-tp[1 - i] * sl[i]).sum(-1).mean() for i in (0, 1))
    if zt is None:
        (scale * lg / n).backward()
    else:
        lx = cross_nce(zs, zt)
        (scale * lg / n + args.xnce * lx).backward()
    with torch.autocast("cuda", torch.bfloat16):
        o = sfwd(loc)
        o = (o[0] if args.xnce else o).float()
    ll = sum((-t * x).sum(-1).mean() for t in tp for x in F.log_softmax(o / 0.1, dim=-1).chunk(args.nlocal))
    (scale * ll / n).backward()
    return (lg.detach() + ll.detach()) / n, [x.detach() for x in sl], lx if lx is None else lx.detach()


if args.gap_probe:   # measurement only, from the checkpoint
    assert start_ep > 0, "--gap_probe reads a trained checkpoint"
    for m in RMODS:
        m.line = False
    torch.manual_seed(123)
    tt, L = teacher_temp(start_ep - 1), []
    for _ in range(args.gap_probe):
        glob_, loc, tv = multicrop(Xtr[torch.randint(0, N, (args.bs,), device=dev)])
        rng = torch.cuda.get_rng_state()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            to = tfwd(tv).float()
            tgt = dict(tfp=(to, centerv))
            if args.own_teacher:
                tgt["tt"] = (tern_teacher(tv), centerq)
            d = {}
            for s, sf, tern in (("fp", sfwd, False), ("t", sfwd_t if args.twin else sfwd, True)):
                torch.cuda.set_rng_state(rng)
                set_qflags(tern)
                so = torch.cat([sf(glob_), sf(loc)]).float()
                for k, (t, c) in tgt.items():
                    d[f"{s}_vs_{k}"] = dino_loss(so, F.softmax((t - c) / tt, dim=-1).chunk(2))[0].item()
        L.append(d)
    q = {k: [l[k] for l in L] for k in L[0]}
    own, other = (q["fp_vs_tfp"], q["t_vs_tt"]) if args.own_teacher else (q["fp_vs_tfp"], q["t_vs_tfp"])
    if QUANTIZED:
        own, other = other, own
    json.dump(dict(epoch=start_ep, batches=args.gap_probe, own=own, other=other, **(q if args.own_teacher else {})),
              open(f"{RUN}/gap_probe.json", "w"))
    print("gap probe written", flush=True)
    raise SystemExit


def adam_step(ep):
    if ep == 0:
        for q in student.head.last.parameters():
            q.grad = None
        if args.own_head:
            for q in student.head_t.last.parameters():
                q.grad = None
    nn.utils.clip_grad_norm_(student.parameters(), 3.0)
    opt.step()


# ---------------- train ----------------
step = start_ep * IPE
FIRST = step   # the first step compiles, minutes long: its parts are announced
if V3:   # masks on the CPU in a worker process, as the official data loader's collate; seeded by step
    import multiprocessing
    mask_pool = multiprocessing.get_context("fork").Pool(1)
    LR3 = args.lr * args.bs / 256 if V3S else args.lr * 4 * math.sqrt(args.bs / 1024)   # v3s: v1 rule; v3: configs/config.py sqrt_wrt_1024
    W3, TW3 = args.warmup * IPE, round(0.3 * args.epochs) * IPE   # warmup_epochs 10; warmup_teacher_temp_epochs 30
for ep in range(start_ep, min(args.epochs, args.stop_ep or args.epochs)):   # nothing to do if a kill came between the last checkpoint and DONE
    t0 = time.time()
    quantized = QUANTIZED or args.own_teacher
    if args.switch_ep and ep == args.switch_ep:  # rounded teacher hands over to full precision
        TMODE = "fp"
        set_bits(teacher, TMODE, QUANTIZED)
    sc0 = snapshot_codes(student) if quantized else None
    tc0 = snapshot_codes(teacher) if quantized else None
    perm = torch.randperm(N, device=dev)
    tot, agree, pull, tent, tot_aux, tot_x, tot_xfp = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    terms3 = {}
    mask_it = mask_pool.imap(collate_masks, range(step, step + IPE), chunksize=4) if V3 else None
    for it in range(IPE if V3 else 0):   # --recipe v3: one step of SSLMetaArch.forward_backward + train.py's do_train
        lr = cos_sched(step, LR3, 1e-6, W3) if step >= W3 else LR3 * step / (W3 - 1)   # CosineScheduler: linspace warmup, then cosine
        wd = cos_sched(step, 0.04, args.wd_end)
        mom = 1 - (1 - args.mom) * (math.cos(math.pi * step / TOTAL) + 1) / 2
        for g in opt.param_groups:   # apply_optim_scheduler; last layer lr 0 for freeze_last_layer_epochs 1
            g["lr"] = (0.0 if g["last"] and step < IPE else lr) * g["lr_mult"]
            g["weight_decay"] = args.qwd if g["qwd"] else wd * g["wd_mult"]
        tt = args.tt0 + (args.tt1 - args.tt0) * step / (TW3 - 1) if step < TW3 else args.tt1
        glob_, loc = multicrop3(Xtr[perm[it * args.bs : (it + 1) * args.bs]])
        masks = torch.from_numpy(next(mask_it)).to(dev)
        idx = masks.flatten().nonzero().flatten()
        mw = (1 / masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(masks)[masks]
        opt.zero_grad(set_to_none=True)
        rng = torch.cuda.get_rng_state()
        obj, passes = 0.0, []
        for k, tern in enumerate((False, True) if args.dual else (QUANTIZED,)):   # --dual: full precision, then ternary (x --dual)
            pw = args.dual if k else 1.0
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                if step == FIRST:
                    stage(f"compiling the teacher{' (ternary)' if k else ''}")
                if args.own_teacher and tern:
                    set_bits(teacher, args.tround, True)
                _, tc, tpatch = tfwd(glob_, None, idx)
                if args.own_teacher and tern:
                    set_bits(teacher, TMODE, False)
                td, ti = sinkhorn(tc, tt).unflatten(0, (2, args.bs)), sinkhorn(tpatch, tt)
            if args.dual:   # same crops, masks and drop-path draws in both passes
                set_qflags(tern)
                torch.cuda.set_rng_state(rng)
            if step == FIRST:
                stage("compiling the student, large crops")
            with torch.autocast("cuda", torch.bfloat16):
                cls, gd, gi = sfwd(glob_, masks, idx)
            lg, r = losses3(td, ti, cls, gd, gi, masks=masks, mw=mw)
            if args.low_mem:
                (pw * lg).backward()
            if step == FIRST:
                stage("compiling the student, small crops")
            with torch.autocast("cuda", torch.bfloat16):
                ld = sfwd(loc)
            ll, rl = losses3(td, ld=ld)
            if args.low_mem:
                (pw * ll).backward()
            else:
                obj = obj + pw * (lg + ll)
            r.update(rl)
            passes.append((lg.detach() + ll.detach(), r, td, gd))
        if step == FIRST:
            stage("compiling the backward pass")
        if not args.low_mem:
            obj.backward()
        for m in (student.backbone, student.dino_head, student.ibot_head):   # clip_grad 3.0 per submodule
            nn.utils.clip_grad_norm_(m.parameters(), 3.0)
        opt.step()
        if not args.tckpt:
            ema_update(mom)
        if it % 20 == 0:
            tot += passes[0][0].item()
            tot_aux += passes[1][0].item() if args.dual else 0
            for i, (_, r, td, gd) in enumerate(passes):
                for n, v in r.items():
                    terms3[n + ("_t" if i else "")] = terms3.get(n + ("_t" if i else ""), 0.0) + v.item()
            td, gd = passes[0][2], passes[0][3]
            agree += (td[0].argmax(-1) == gd[args.bs :].argmax(-1)).float().mean().item()
            tent += -(td[0] * td[0].clamp_min(1e-12).log()).sum(-1).mean().item()
            with open(f"{RUN}/progress.tmp", "w") as f:
                json.dump(dict(ep=ep, it=it, ipe=IPE, epochs=args.epochs, t=time.time()), f)
            os.replace(f"{RUN}/progress.tmp", f"{RUN}/progress.json")
        r0 = passes[0][1]
        del passes, obj, cls, gd, gi, ld, td, ti, tc, tpatch
        step += 1
        if args.max_steps and step == args.max_steps // 3:
            torch.cuda.synchronize()
            tb = time.time()
        if args.max_steps and step >= args.max_steps:
            torch.cuda.synchronize()
            dt = (time.time() - tb) / (step - args.max_steps // 3)
            print(json.dumps({k: round(v.item(), 4) for k, v in r0.items()} | dict(tt=tt, lr=lr, n_masked=idx.numel())), flush=True)
            print(f"bench: {dt * 1000:.0f} ms/step -> {dt * IPE:.1f}s/epoch, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            raise SystemExit
    for it in range(0 if V3 else IPE):
        lr = cos_sched(step, args.lr * args.bs / 256, 1e-6, args.warmup * IPE)
        wd = cos_sched(step, 0.04, args.wd_end)
        mom = 1 - (1 - args.mom) * (math.cos(math.pi * step / TOTAL) + 1) / 2
        for i, g in enumerate(opt.param_groups):
            g["lr"] = lr
            if i == 0:
                g["weight_decay"] = wd
        if args.twin:
            for g, g0 in zip(opt_t.param_groups, opt.param_groups):
                g["lr"], g["weight_decay"] = g0["lr"], g0["weight_decay"]
        glob_, loc, tv = multicrop(Xtr[perm[it * args.bs : (it + 1) * args.bs]])
        glob_, loc, tv = mine(glob_), mine(loc), mine(tv)
        glob2, loc2, tv2 = glob_, loc, tv
        if args.pass_views:   # own crops, from the step alone so resume holds; put back after, so the first pass's stream stays the bar's
            rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            torch.manual_seed(args.seed + 7 + step)
            glob2, loc2, tv2 = multicrop(Xtr[perm[it * args.bs : (it + 1) * args.bs]])
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state(rng[1])
        if args.pq:   # one draw per layer per step, shared by the global and local crops
            for m, v in zip(QMODS, torch.rand(len(QMODS), generator=pq_gen, device=dev) < args.pq):
                m.qflag.copy_(v)
        tt = teacher_temp(ep)
        tern = bool(args.alt and step % 2)   # --alt: this step's one pass and one teacher forward
        if args.line:
            al = set_line(LMODS, line_gen)
            tern = al >= 0.5
            set_bits(teacher, "line", tern)
        if step == FIRST:
            stage("compiling the teacher")
        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                keyq = args.own_teacher and args.xkey == "t"   # the keys come from the ternary teacher forward
                teacher.feat = bool(args.xnce) and (not keyq or bool(args.xnce_fp))
                to = None if tern else tfwd(tv)
                if teacher.feat:
                    to, zt = to
                    zt_fp = zt
                teacher.feat = False
                to = None if tern else to.float()
                teacher.feat = bool(args.xnce) and keyq
                toq = tern_teacher(tv2) if args.own_teacher and (tern or not ONE) else to
                if teacher.feat:
                    toq, zt = toq
                teacher.feat = False
            if args.line:
                set_bits(teacher, TMODE, False)
            if args.dual:   # the second pass replays the first one's drop-path draws
                set_qflags(QUANTIZED or tern or args.seq == 2)
            if args.dual or args.twin:
                rng = torch.cuda.get_rng_state()
            if step == FIRST:
                stage("compiling the student")
            if args.xnce and not args.low_mem:
                og, zs = sfwd(glob_)
                so = torch.cat([og, sfwd(loc)[0]]).float()
                zs_fp = zs
            else:
                so = None if args.low_mem or args.crop_split else torch.cat([sfwd(glob_), sfwd(loc)]).float()
        tp = F.softmax(((toq - centerq) if tern else (to - centerv)) / tt, dim=-1).chunk(2)
        tq = F.softmax((toq - centerq) / tt, dim=-1).chunk(2) if args.own_teacher and not ONE else tp
        w = sum((a * (a.clamp_min(1e-12).log() - b.clamp_min(1e-12).log())).sum(-1) for a, b in zip(tp, tq)) if args.dis_weight else 1.0
        if args.dis_weight:
            w = w / w.mean()
        c = args.cross
        if args.low_mem:
            opt.zero_grad(set_to_none=True)
            loss, sl, lx = low_mem_pass(glob_, loc, tp, 1.0, zt_fp if args.xnce_fp or args.xnce and not args.dual else None)
            lx_fp = lx
        elif args.crop_split:
            loss, sl = half_pass(glob_, loc, tp, step % 2)
        else:
            loss, sl = dino_loss(so, [(1 - c) * a + c * b for a, b in zip(tp, tq)] if c else tq if args.seq == 2 else tp, w)
        obj = args.dual * loss if args.alt and tern else loss
        if args.seq:   # Gauss-Seidel: the second pass sees the first one's step
            opt.zero_grad(set_to_none=True)
            (args.dual * loss if args.seq == 2 else loss).backward()
            adam_step(ep)
        if args.dual and not ONE:
            torch.cuda.set_rng_state(rng)
            set_qflags(not QUANTIZED and args.seq != 2)
            if args.low_mem:
                aux, sl2, lx = low_mem_pass(glob2, loc2, tq, args.dual, zt if args.xnce else None)
            elif args.xnce:
                with torch.autocast("cuda", torch.bfloat16):
                    og, zs = sfwd(glob2)
                    so2 = torch.cat([og, sfwd(loc2)[0]]).float()
                aux, sl2 = dino_loss(so2, tq)
                lx = cross_nce(zs, zt)
            elif args.crop_split:
                aux, sl2 = half_pass(glob2, loc2, tq, 1 - step % 2)
            else:
                with torch.autocast("cuda", torch.bfloat16):
                    so2 = sfwd(loc2[: 2 * args.bs] if args.tq_coarse == 2 else loc2).float() if args.tq_coarse else torch.cat([sfwd(glob2), sfwd(loc2)]).float()
                aux, sl2 = dino_loss(so2, [(1 - c) * b + c * a for a, b in zip(tp, tq)] if c else tp if args.seq == 2 else tq, w)
            obj = aux if args.seq == 2 else args.dual * aux if args.seq else loss + args.dual * aux
            if args.seq == 2:   # loss, aux, sl keep meaning full-precision pass, ternary pass, full-precision log-probs
                loss, aux, sl = aux, loss, sl2
            tot_aux += aux.item() if it % 20 == 0 else 0
        if args.xnce:
            if not args.dual and not args.low_mem:
                lx = cross_nce(zs, zt)
            if args.xnce_fp:
                if not args.low_mem:
                    lx_fp = cross_nce(zs_fp, zt_fp)
                    obj = obj + args.xnce * lx_fp
                tot_xfp += lx_fp.item() if it % 20 == 0 else 0
            obj = obj + args.xnce * lx
            tot_x += lx.item() if it % 20 == 0 else 0
        if args.qpull:  # relative squared distance of latent weights from their rounded values, averaged over layers
            pen = sum(((m.weight - quant_w(m.weight, args.bits).detach()) ** 2).mean() / m.weight.detach().pow(2).mean()
                      for m in QMODS) / len(QMODS)
            obj = obj + args.qpull * pen
            pull += pen.item() if it % 20 == 0 else 0
        if args.route:
            opt.zero_grad(set_to_none=True)
            routed_backward(RMODS, None if tern else loss, obj if tern else None if args.alt else args.dual * aux,
                            args.route, args.band)
        elif not args.low_mem:
            if step == FIRST:
                stage("compiling the backward pass")
            opt.zero_grad(set_to_none=True)
            obj.backward()
        if WS > 1:
            sync_grads()
        adam_step(ep)
        if not args.tckpt:
            ema_update(mom)
        if args.twin:   # same drop-path draws as the full-precision pass, so the run's RNG stream is a plain run's
            torch.cuda.set_rng_state(rng)
            with torch.autocast("cuda", torch.bfloat16):
                so_t = torch.cat([sfwd_t(glob_), sfwd_t(loc)]).float()
            aux = dino_loss(so_t, tp)[0]
            opt_t.zero_grad(set_to_none=True)
            aux.backward()
            if ep == 0:
                for q in student_t.head.last.parameters():
                    q.grad = None
            nn.utils.clip_grad_norm_(student_t.parameters(), 3.0)
            opt_t.step()
            ema_update(mom, student_t, teacher_t)
            tot_aux += aux.item() if it % 20 == 0 else 0
        with torch.no_grad():
            if not tern:
                centerv = centerv * 0.9 + mean_over_ranks(to.mean(0, keepdim=True)) * 0.1
            if args.own_teacher and (tern or not ONE):
                centerq = centerq * 0.9 + mean_over_ranks(toq.mean(0, keepdim=True)) * 0.1
            agree += (tp[1 - step % 2 if args.crop_split else 0].argmax(-1) == sl[1].argmax(-1)).float().mean().item() if it % 20 == 0 else 0
        if args.line:   # mid-segment steps aren't logged
            lf, lt = loss.detach() if al == 0 or lf is None else lf, loss.detach() if al == 1 or lt is None else lt
            tot += lf.item() if it % 20 == 0 else 0
            tot_aux += lt.item() if it % 20 == 0 else 0
        elif tern:
            tot_aux += loss.item() if it % 20 < 2 else 0
        else:
            tot += loss.item() if it % 20 < 1 + args.alt else 0
        if it % 20 == 0:  # teacher output sharpness: entropy of its targets (max log K = 8.32 means flat)
            with torch.no_grad():
                tent += -(tp[0] * tp[0].clamp_min(1e-12).log()).sum(-1).mean().item()
        if it % 20 == 0:
            with open(f"{RUN}/progress.tmp", "w") as f:
                json.dump(dict(ep=ep, it=it, ipe=IPE, epochs=args.epochs, t=time.time()), f)
            os.replace(f"{RUN}/progress.tmp", f"{RUN}/progress.json")
        step += 1
        if args.probe_kl:
            print(json.dumps(dict(step=step, kl_tq=teacher_quant_kl())), flush=True)
            if step >= args.probe_kl:
                raise SystemExit
        if args.max_steps and step == args.max_steps // 3:
            torch.cuda.synchronize()
            tb = time.time()
        if args.max_steps and step >= args.max_steps:
            torch.cuda.synchronize()
            dt = (time.time() - tb) / (step - args.max_steps // 3)
            print(f"bench: {dt * 1000:.0f} ms/step -> {dt * IPE:.1f}s/epoch, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            raise SystemExit
    nlog = len(range(0, IPE, 20))
    rec = dict(ep=ep, loss=tot / nlog, agree=agree / nlog, lr=lr, mom=mom, sec=round(time.time() - t0, 1))
    rec["t_ent"] = tent / nlog
    rec.update({n: v / nlog for n, v in terms3.items()})
    if args.qpull:
        rec["pull"] = pull / nlog
    if args.dual or args.twin:
        rec["loss_aux"] = tot_aux / nlog
    if args.xnce:
        rec["loss_x"] = tot_x / nlog
    if args.xnce_fp:
        rec["loss_x_fp"] = tot_xfp / nlog
    if args.route:
        rec["band_frac"] = band_share(RMODS, args.band)
    if args.own_teacher:
        rec.update(cell_log(RMODS, S0))
    if args.fp_lora:
        rw, rq = lora_rel(student.backbone, BitLinear)
        rec["uv_rel_w"], rec["uv_rel_q"] = sum(rw) / len(rw), sum(rq) / len(rq)
        with open(f"{RUN}/uv_rel.jsonl", "a") as f:
            f.write(json.dumps(dict(ep=ep, uv_rel_w=rw, uv_rel_q=rq)) + "\n")
    if quantized:
        rec["flip_s"] = flip_rate(sc0, snapshot_codes(student))
        rec["flip_t"] = flip_rate(tc0, snapshot_codes(teacher))
    final = ep == args.epochs - 1
    if final or (ep + 1) % args.eval_every == 0:
        stage(f"epoch {ep + 1} trained, measuring k-NN")
        rec.update(evaluate(final))
    log(rec)
    twin_ck = dict(student_t=student_t.state_dict(), teacher_t=teacher_t.state_dict(), opt_t=opt_t.state_dict()) if args.twin else {}
    if WS == 1 or RANK == 0 and args.stop_ep == ep + 1:   # several GPUs: only at the end, no resume
      torch.save(dict(student=student.state_dict(), teacher=teacher.state_dict(), opt=opt.state_dict(),
                    center=centerv, centerq=centerq, epoch=ep, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                    **twin_ck), CK + ".tmp")
      os.replace(CK + ".tmp", CK)
    if args.stop_ep and ep + 1 >= args.stop_ep:
        break
open(f"{RUN}/DONE", "w").close()
