"""bitssl: self-supervised ViT-S/8 with ternary or full-precision weights, one module per method (methods/<name>.py,
interface in CODE.md). Run from ~/cvpr-aarush/bitssl:  train.py --method ijepa --bits t --teacher fp --arm ijepa/<run>

A teacher (EMA methods only) is the EMA of the online part's latent full-precision weights, as in BitDINO:
  --teacher fp     forward in full precision (BitDINO's "LF")
  --teacher round  forward ternarized like the student (BitDINO's "LT")
Teachers of a ternary student share its 8-bit activations, so arms differ only in teacher weight precision.
--bits fp --teacher round (bitssl/reverse, BitDINO's --tround t): full-precision student, its EMA teacher forwarded
                 ternary-rounded with 8-bit activations (the teacher is the low-bit model).
Mechanism teachers (bitssl/mech, ternary student only; core.mech_w):
  --teacher noise       rounded + a fixed random Gaussian direction per tensor, scaled to ||W - Q(W)||_F every step
  --teacher rescaled    latent weights rescaled per tensor to ||Q(W)||_F
  --teacher mlp-latent  latent fc1/fc2, rounded qkv/proj
  --teacher attn-latent latent qkv/proj, rounded fc1/fc2
  --teacher b0-rounded  latent weights everywhere except block 0, which is rounded
  --teacher clipped     latent weights clamped to [-s, s], s = the quantizer's absmean scale
  --teacher attn-qk-rescaled  attn-latent, but the q and k rows of the latent qkv weight rescaled to the norms of
                        their rounded rows (attention logits at the rounded scale; v, proj latent; MLP rounded)
--latent_clamp c clamps the student's latent BitLinear weights to [-c*s, c*s] after every optimizer step.
--ste_clip 1 passes the student's weight gradient only where |w| <= s (hard-tanh STE, core.ste_clip).
Fixes (bitssl/fix, review/mechanism_review.md section 7):
  --pq p        student trained at both precisions: per BitLinear per step, with probability p the rounded forward
                (ternary weights with STE, 8-bit activations), else the latent / full-precision one. Eval: a ternary
                student is evaluated rounded, a full-precision one in full precision, as without --pq.
  --teacher sf  EMA of the student's rounded encoder weights Q(w), started from Q(w0), forwarded unrounded (BitDINO's SF).
  --pq_norm 1   with --pq or --dual: the latent branch's weights rescaled per tensor to ||Q(w)||_F (scale detached).
  --dual l      every step loss = L(student in its own precision) + l * L(student in the other one: latent for a ternary
                student, rounded + 8-bit activations for a full-precision one), same batch, masks and teacher targets.
  --pcgrad 1    as --dual, with no weight: each pass is backpropagated on its own, and the other-precision gradient
                g2 loses only its component against the own-precision gradient g1 (one-sided PCGrad, whole network):
                g2 -= min(0, g1.g2) / |g1|^2 * g1; the update is g1 + g2. g1 is never changed. Logs pc_cos (cosine of
                g1, g2), pc_conflict (share of logged steps with g1.g2 < 0), pc_kept (|g2 projected| / |g2|).
  --gate 1      with --dual: every step the second (other-precision) pass runs with probability p = JS / log 2, the
                Jensen-Shannon divergence between the student's ternary and full-precision neighbour distributions on
                64 fixed training images (no grad): per image, softmax over the other 63 images' cosine similarity of
                the mean-pooled tokens at the k-NN temperature 0.07. p is 0 when both precisions rank neighbours alike;
                it reaches 1 only if both are sharp and disagree (unrelated random features give about 0.17); no threshold. Draws from an own generator, so batches and masks are
                unchanged. Logs gate_p (mean p), extra_share (share of steps with the second pass), smis_cos.
  --gate 2      with --dual: loss-gap gate. Every step, on the first 64 images of the batch (no grad, same crops,
                masks and targets for both), the method's loss with the student in its own precision and in the other
                one; the second pass runs when the other precision's loss is higher (it is behind on the objective).
                No constant. Logs extra_share and gate_gap (mean other-minus-own loss on the 64 images).
  --gap_probe N measurement only: from the run's checkpoint, the same two losses on N full training batches,
                to <arm>/gap_probe.json. With --own_teacher, both forwards against both teacher forwards, same draws:
                fp_vs_tfp, t_vs_tfp, fp_vs_tt, t_vs_tt (forward _vs_ teacher forward; own = fp_vs_tfp, other = t_vs_tt).
  --layer_log 1 every epoch, per-layer ternary vs full-precision cosine of student and teacher on 64 fixed val images
                (block outputs, and each BitLinear on the same input) to <arm>/layers.jsonl.
  --layer_probe N  measurement only: the same per-layer cosines from the run's checkpoint on N val images, to
                <arm>/layer_probe.json.
  --split f     both precisions in ONE pass (cost of plain training): in every training forward of the student's
                encoder, the first f of the batch's samples run ternary (ternary weights with STE, 8-bit activations),
                the rest with the latent / full-precision weights (a ternary student keeps its 8-bit activations
                there, as in --dual). The loss is the usual batch mean, so its gradient is the two-loss gradient with
                each loss on its share of the batch. Eval as without --split. Excludes --pq / --dual / --pcgrad.
  --dual_frac f with --dual: the second (other-precision) pass runs on only the first f of the batch (own crops,
                masks and teacher targets for those images; no replay), cost about 1 + f of the second pass.
Dual-model search (bitssl/dual, dualmodel/IMPL.md):
  --own_teacher 1  with --bits fp --teacher round --dual: each pass predicts the teacher in its own precision: the
                full-precision pass the teacher's full-precision forward (full-precision activations), the ternary pass
                its ternary forward (8-bit activations). knn_t = full-precision teacher, knn_tq = teacher made ternary.
  --fp_lora r   with --own_teacher, or alone on the full-precision-only recipe (parameter-matched baseline): every encoder BitLinear gets a rank-r term U @ V that only its full-precision forward
                adds to the weights (core.add_private); weight decay --qwd, in the teacher's EMA. Logs uv_rel_w, uv_rel_q
                (mean ||U @ V|| / ||W||, / ||W - Q(W)||), per layer in <arm>/uv_rel.jsonl.
  --switch 1    (cut by the red team, never screened) with --own_teacher: one LayerNorm affine and BitLinear bias per precision, and a per-output-channel gain
                on the ternary weights (core.add_private), all in the teacher's EMA.
Dual-model search, round 2 (bitssl/dual2, dualmodel2/IMPL.md), all with --own_teacher:
  --route m --band b  the two passes' gradients of encoder BitLinear weights kept apart and combined per weight (core.routed_backward):
                band = ||w|/s - 0.5| < b on the current weights. m = 1: interior weights only the full-precision gradient,
                band weights only the ternary one; m = 2: interior only the full-precision one, band both. The ternary
                gradient keeps the --dual weight; everything else sums; clip after. Logs band_frac every epoch.
  --alt 1       one pass per step: first step full precision, next step ternary (--dual weight), and so on, EMA every step.
                With --route the step's gradient is masked: to the interior (m = 1 only) on full-precision steps, to the band
                on ternary steps. loss and loss_aux stay the two passes' own; logged on it % 20 == 1, so both are fresh.
  --own_head 1  I-JEPA: one predictor per precision, duplicated at init (model.pred_t). Neither is published.
  --dis_weight 1  each pass's per-target-block loss times d / mean(d), d = mean cosine distance of the two teacher forwards
                over the block (detached). Logs loss_plain, the unweighted full-precision loss.
  --cross c     each pass's target = (1 - c) * own teacher forward + c * the other one (layer-normed features). No extra
                forward: --cross and --dis_weight run both teacher forwards on the first pass and reuse them on the second.
                --gap_probe turns both off, so its four lists stay pure.
Dual-model search, round 2, second batch (dualmodel2/SHORTLIST2.md), all with --own_teacher:
  --line 1      one pass per step at a point of the segment W -> Q(W): alpha from core.set_line, the same in every encoder
                layer; the teacher at the same alpha on its own weights; 8-bit activations from alpha 0.5. No --dual weight.
                Evaluation at the endpoints. loss / loss_aux = the last alpha 0 / alpha 1 steps.
  --tq_coarse 1 the ternary pass keeps a random half of each context (own generator), padded to half the block.
  --seq 1       Adam step between the passes: full-precision pass, step, ternary pass at the updated W (same draws), step.
                Same schedule per batch, one EMA update per batch. Both steps clipped on their own.
                --seq 2: the ternary pass first, then the full-precision pass at the updated W.
  --secant 1    logging only: c = (g_t - g_fp) . D / ||D||^2 per BitLinear, every step, to <arm>/secant.jsonl (core.secant_backward).
Every --own_teacher run logs s_rel (mean s / s at init), zero_share, wq_norm, beyond_s each epoch (core.cell_log).
Dual-model search, round 3 (bitssl/dual3, dualmodel3/IMPL.md), default off, on every recipe unless stated:
  --ctx_trim 1  I-JEPA: context padded to the shortest of methods.ijepa.TRIM that holds the batch, not to the 49-token block
                area. Padding is invisible, so same model, same loss.
  --ctx_crop c  I-JEPA: random resized crop area lower bound (default 0.3).
  --stem hmlp   patch embedding in two non-overlapping stages (core.HMLP), full precision.
  --ffn swiglu  encoder MLP fc3(silu(fc1(x)) * fc2(x)), hidden 8d / 3, all three ternary BitLinears.
  --branch_norm 1  a LayerNorm at the end of each residual branch, shared by both forwards.
  --low_mem 1   backward after each pass, so the first graph is freed: the same gradient, one clip, one Adam step.
  --pass_views 1  with --own_teacher: the ternary pass draws its own crops and masks of the same images, seeded by the step.
                The first pass's stream stays the bar's.
Copying a finished full-precision model (METHOD_BRIEF.md, LeJEPA only; the names mean the same in dino_train.py):
  --tckpt C     every student view predicts the mean of the frozen model's two global embeddings (methods/lejepa.py); C is the
                checkpoint of a finished full-precision run. --init_tckpt 1: the student also starts from its weights.
  --init_from C a new run from epoch 0 whose student starts from C's weights; no frozen model.
  --branch C    a run without an own checkpoint goes on from C (weights, optimizer, epoch, RNG) with the method's own loss."""
import argparse, copy, importlib, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import (QOFF, QON, BitLinear, Block, SwitchNorm, ViT, add_private, band_share, cell_log, cell_scale, center, codes, dev,
                  draw_pq, init, knn, linear_probe, load_data, lora_rel, quant_w, rankme, routed_backward, secant_backward,
                  set_bits, set_line, set_pq, set_qflags)

p = argparse.ArgumentParser()
p.add_argument("--method", required=True)
p.add_argument("--arm", required=True, help="run folder, <method>/<run>")
p.add_argument("--bits", choices=["fp", "t"], required=True)
p.add_argument("--teacher", choices=["fp", "round", "noise", "rescaled", "mlp-latent", "attn-latent", "b0-rounded", "clipped",
                                         "attn-qk-rescaled", "sf"],
               default="fp",
               help="EMA methods; a full-precision student allows fp or round")
p.add_argument("--latent_clamp", type=float, default=0.0, help="clamp student latent weights to +-c * absmean (0 = off)")
p.add_argument("--ste_clip", type=int, default=0, help="1 = student weight gradient only where |w| <= absmean")
p.add_argument("--pq", type=float, default=0.0, help="student: per layer per step, rounded forward with this probability, else latent")
p.add_argument("--pq_norm", type=int, default=0, help="1 = with --pq / --dual, latent branch rescaled to ||Q(w)||_F")
p.add_argument("--dual", type=float, default=0.0, help="loss = L(own precision) + this * L(other precision), same batch")
p.add_argument("--pcgrad", type=int, default=0, help="1 = --dual without a weight: other-precision gradient projected off g1")
p.add_argument("--gate", type=int, default=0, help="with --dual: 1 = JS neighbour gate, 2 = loss-gap gate")
p.add_argument("--split", type=float, default=0.0, help="one pass: first f of the batch ternary, the rest full precision")
p.add_argument("--dual_frac", type=float, default=1.0, help="with --dual: second pass on this fraction of the batch")
p.add_argument("--own_teacher", type=int, default=0, help="1 = each --dual pass predicts the teacher in its own precision")
p.add_argument("--fp_lora", type=int, default=0, help="rank of a full-precision-only U @ V on every encoder BitLinear")
p.add_argument("--switch", type=int, default=0, help="1 = LayerNorm affine, bias and ternary gain per precision")
p.add_argument("--route", type=int, default=0, choices=[0, 1, 2], help="gradients by cell: 1 = interior fp, band ternary; 2 = interior fp, band both")
p.add_argument("--band", type=float, default=0.1, help="--route: half-width of the band around |w| = s / 2, in units of s")
p.add_argument("--alt", type=int, default=0, help="1 = one pass per step, alternating precision")
p.add_argument("--own_head", type=int, default=0, help="1 = one predictor per precision")
p.add_argument("--dis_weight", type=int, default=0, help="1 = per-block loss weighted by the two teacher forwards' distance")
p.add_argument("--cross", type=float, default=0.0, help="share of the other precision's teacher forward in each pass's target")
p.add_argument("--line", type=int, default=0, help="1 = one pass per step, at a sampled point between W and Q(W)")
p.add_argument("--tq_coarse", type=int, default=0, choices=[0, 1], help="1 = the ternary pass on a random half of the context")
p.add_argument("--seq", type=int, default=0, choices=[0, 1, 2], help="optimizer step between the two passes: 1 = full precision first, 2 = ternary first")
p.add_argument("--secant", type=int, default=0, help="1 = log the curvature along Q(W) - W per layer, secant.jsonl")
p.add_argument("--ctx_trim", type=int, default=0, help="I-JEPA: 1 = context padded to a short length, not the block area")
p.add_argument("--ctx_crop", type=float, default=0.3, help="I-JEPA: random resized crop area lower bound")
p.add_argument("--stem", choices=["linear", "hmlp"], default="linear", help="patch embedding: hmlp = two non-overlapping stages")
p.add_argument("--ffn", choices=["gelu", "swiglu"], default="gelu", help="encoder block MLP")
p.add_argument("--branch_norm", type=int, default=0, help="1 = a LayerNorm at the end of each residual branch")
p.add_argument("--pass_views", type=int, default=0, help="1 = the ternary pass draws its own crops and masks of the same images")
p.add_argument("--low_mem", type=int, default=0, help="1 = backward per pass, same gradient, lower peak")
p.add_argument("--gap_probe", type=int, default=0, help="measurement only: own vs other precision loss on N batches")
p.add_argument("--layer_log", type=int, default=0, help="1 = per-layer precision mismatch every epoch, layers.jsonl")
p.add_argument("--layer_probe", type=int, default=0, help="measurement only: per-layer mismatch on N val images")
p.add_argument("--conflict_probe", type=int, default=0,
               help="measurement only: from the run's checkpoint, N training batches through both passes, per-tensor "
                    "gradient agreement to <arm>/conflict_probe.json, no update; needs --dual or --pcgrad")
p.add_argument("--tckpt", default="", help="LeJEPA: checkpoint of a finished full-precision run, frozen, that the student copies")
p.add_argument("--init_tckpt", type=int, default=0, help="1 = the student starts from --tckpt's weights (encoder and projector)")
p.add_argument("--init_from", default="", help="LeJEPA: checkpoint whose weights the student starts from, at epoch 0")
p.add_argument("--branch", default="", help="LeJEPA: checkpoint a new run continues from, without copying; a resumed run ignores it")
p.add_argument("--desc", default="", help="plain-words run description (filled in when empty)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--bs", type=int, default=512)
p.add_argument("--lr", type=float, default=None, help="per 256 images; default from the method")
p.add_argument("--beta2", type=float, default=None)
p.add_argument("--wd", type=float, default=None, help="weight decay on full-precision matrices, start of cosine")
p.add_argument("--wd_end", type=float, default=None)
p.add_argument("--qwd", type=float, default=0.05, help="constant wd on BitLinear latent weights")
p.add_argument("--dpr", type=float, default=None, help="drop path rate of the encoder")
p.add_argument("--mom", type=float, default=0.996, help="EMA momentum at step 0, cosine to 1 (every EMA method)")
p.add_argument("--dim", type=int, default=384)
p.add_argument("--depth", type=int, default=12)
p.add_argument("--heads", type=int, default=6)
p.add_argument("--patch", type=int, default=8)
p.add_argument("--gres", type=int, default=64)
p.add_argument("--lres", type=int, default=32)
p.add_argument("--nlocal", type=int, default=6)
p.add_argument("--gmin", type=float, default=0.25, help="global crop min area (multi-crop methods)")
p.add_argument("--lmax", type=float, default=0.25, help="local crop max area (multi-crop methods)")
p.add_argument("--pred_depth", type=int, default=6, help="I-JEPA predictor")
p.add_argument("--pred_dim", type=int, default=192)
p.add_argument("--dec_depth", type=int, default=4, help="MAE decoder")
p.add_argument("--dec_dim", type=int, default=256)
p.add_argument("--mask_ratio", type=float, default=0.75)
p.add_argument("--lamb", type=float, default=0.05, help="LeJEPA SIGReg weight")
p.add_argument("--slices", type=int, default=1024, help="LeJEPA SIGReg random directions per step")
p.add_argument("--proj_dim", type=int, default=128, help="LeJEPA projector output")
p.add_argument("--vc_var", type=float, default=None, help="C-JEPA VICReg variance weight")
p.add_argument("--vc_cov", type=float, default=None, help="C-JEPA VICReg covariance weight")
p.add_argument("--eval_every", type=int, default=10)
p.add_argument("--max_steps", type=int, default=0, help="stop early (benchmarking)")
p.add_argument("--compile", type=int, default=1)
p.add_argument("--skip0", type=int, default=0, help="skip the step-0 evaluation")
p.add_argument("--stop_ep", type=int, default=0, help="exit after this many epochs")
args = p.parse_args()
M = importlib.import_module(f"methods.{args.method}")
for k, v in M.DEFAULTS.items():
    if getattr(args, k) is None:
        setattr(args, k, v)
if args.gate and not args.dual:
    p.error("--gate needs --dual (the weight of the second pass)")
if args.conflict_probe and not (args.dual or args.pcgrad):
    p.error("--conflict_probe needs --dual or --pcgrad (the two passes)")
if args.pcgrad and (args.dual or args.pq):
    p.error("--pcgrad replaces --dual (no weight) and excludes --pq")
if args.split and (args.pq or args.dual or args.pcgrad or args.ste_clip or not M.EMA):
    p.error("--split goes with an EMA method and excludes --pq / --dual / --pcgrad / --ste_clip")
if args.dual_frac != 1.0 and not (args.dual and not args.gate):
    p.error("--dual_frac needs --dual without --gate")
DUAL = bool(args.dual or args.pcgrad)
if (args.pq or DUAL) and (args.ste_clip or not M.EMA):
    p.error("--pq / --dual go with an EMA method and without --ste_clip")
if (args.pq and args.dual) or (args.pq_norm and not (args.pq or DUAL)):
    p.error("--pq and --dual exclude each other; --pq_norm needs one of them")
if args.bits == "fp" and (args.teacher not in ("fp", "round") or args.latent_clamp or args.ste_clip):
    p.error("a full-precision student allows --teacher fp or round; other teachers, --latent_clamp, --ste_clip need --bits t")
if args.own_teacher and not (args.dual and args.bits == "fp" and args.teacher == "round" and not args.gate
                             and args.dual_frac == 1.0):
    p.error("--own_teacher goes with --bits fp --teacher round --dual, no --gate / --dual_frac")
if args.switch and not args.own_teacher:
    p.error("--switch goes with --own_teacher")
if args.fp_lora and not args.own_teacher and not (args.bits == "fp" and args.teacher == "fp" and not (DUAL or args.pq or args.split)):
    p.error("--fp_lora: with --own_teacher, or the full-precision-only recipe (--bits fp --teacher fp)")
B2 = args.line or args.tq_coarse or args.seq or args.secant
if (args.route or args.alt or args.own_head or args.dis_weight or args.cross or B2) and not args.own_teacher:
    p.error("--route / --alt / --own_head / --dis_weight / --cross / --line / --tq_coarse / --seq / --secant go with --own_teacher")
if (args.own_head or args.dis_weight or args.cross or args.tq_coarse) and args.method != "ijepa":
    p.error("--own_head / --dis_weight / --cross / --tq_coarse: I-JEPA only here (dino_train.py has its own)")
if args.line and (args.route or args.alt or args.own_head or args.dis_weight or args.cross or args.tq_coarse or args.seq or args.secant):
    p.error("--line: one pass, one forward: alone, or with --fp_lora")
if (args.seq or args.secant) and (args.route or args.alt or args.secant and args.seq):
    p.error("--seq and --secant exclude each other, --route and --alt")
if args.seq == 2 and (args.cross or args.dis_weight):
    p.error("--cross / --dis_weight read both teacher forwards on the full-precision pass, so that pass must come first")
if args.alt and (args.dis_weight or args.cross):
    p.error("--dis_weight / --cross need both teacher forwards every step, so not --alt")
if (args.ctx_trim or args.ctx_crop != 0.3) and args.method != "ijepa":
    p.error("--ctx_trim / --ctx_crop: I-JEPA only")
if args.ctx_trim and args.tq_coarse:
    p.error("--tq_coarse pads to half of the block, not of a trimmed context")
if args.low_mem and (args.route or args.alt or args.line or args.seq or args.secant or args.pcgrad):
    p.error("--low_mem: the plain step, no --route, --alt, --line, --seq, --secant, --pcgrad")
if args.pass_views and (not args.own_teacher or args.dis_weight or args.cross or args.alt or args.line):
    p.error("--pass_views goes with --own_teacher, two passes, one teacher forward each: no --dis_weight, --cross, --alt, --line")
if (args.tckpt or args.init_from or args.branch) and args.method != "lejepa":
    p.error("--tckpt / --init_from / --branch: LeJEPA only here (dino_train.py has its own)")
if bool(args.tckpt) + bool(args.init_from) + bool(args.branch) > 1 or (args.init_tckpt and not args.tckpt):
    p.error("--tckpt, --init_from and --branch exclude each other; --init_tckpt needs --tckpt")
if not args.desc:
    who = "full-precision student" if args.bits == "fp" else "ternary student"
    if (args.bits == "t" or args.teacher == "round") and M.EMA:
        who += {"round": ", rounded teacher", "fp": ", full-precision teacher",
                "sf": ", teacher = average of the student's rounded weights, unrounded"}.get(args.teacher, f", teacher {args.teacher}")
    if args.pq:
        who += f", student trained at both precisions ({args.pq:g} of layers per step rounded)"
    if args.dual:
        who += f", student trained at both precisions (second loss on the other precision, weight {args.dual:g})"
    if args.gate:
        who += ", second pass only when the student has drifted since its last correction"
    if args.pcgrad:
        who += ", student trained at both precisions (second gradient with its conflicting part removed, no weight)"
    if args.split:
        who += f", student trained at both precisions in one pass ({args.split:g} of each batch ternary)"
    if args.pq_norm:
        who += ", unrounded weights scaled to the rounded size"
    if args.latent_clamp:
        who += f", latent weights clamped to {args.latent_clamp:g}x absmean"
    if args.ste_clip:
        who += ", no gradient to out-of-range hidden weights"
    args.desc = f"{M.NAME}, {who}"

torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 64   # online and teacher encoders share ViT.forward: train, eval, probe shapes
RUN = args.arm
os.makedirs(RUN, exist_ok=True)

Xtr, Ytr, Xva, Yva, ndup = load_data(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
N = Xtr.shape[0]
IPE = N // args.bs
TOTAL = IPE * args.epochs

# ---------------- models ----------------
enc = ViT(args, args.dpr)
model = M.build(args, enc).to(dev)
model.apply(init)
if args.fp_lora or args.switch:
    add_private(enc, BitLinear, args.fp_lora, args.switch, torch.Generator(dev).manual_seed(args.seed + 4))
if args.own_head:   # no RNG drawn: the stream stays the bar's
    model.pred_t = copy.deepcopy(model.pred)
    model.heads.append(model.pred_t)
QUANTIZED = args.bits != "fp"
A8 = QUANTIZED or (M.EMA and args.teacher == "round")   # some network forwards ternary + A8 (reverse: the teacher only)
set_bits(enc, args.bits, QUANTIZED)


@torch.no_grad()
def clamp_latent(c):
    """--latent_clamp: the student's latent BitLinear weights to [-c * s, c * s], s = absmean before the clamp."""
    for m in enc.modules():
        if isinstance(m, BitLinear):
            s = m.weight.abs().mean()
            m.weight.clamp_(-c * s, c * s)


if args.latent_clamp:
    clamp_latent(args.latent_clamp)   # at init too, so the teacher copy starts inside the range
teacher = None
if M.EMA:
    teacher = copy.deepcopy(model.online)
    for q in teacher.parameters():
        q.requires_grad = False
    for b in teacher.modules():
        if isinstance(b, Block):
            b.dpr = 0.0
    TMODE = "fp" if args.own_teacher else "t" if args.teacher == "round" else args.teacher
    if TMODE == "noise":   # own generator: the global RNG stream (batches, masks) stays the same as the other arms'
        g = torch.Generator(dev).manual_seed(args.seed + 1)
        for m in teacher.modules():
            if isinstance(m, BitLinear):
                d = torch.randn(m.weight.shape, generator=g, device=dev)
                m.register_buffer("noise_dir", d / d.norm(), persistent=False)


LATENT_PART = {"mlp-latent": ("fc1", "fc2"), "attn-latent": ("qkv", "proj"), "attn-qk-rescaled": ("qkv", "proj")}


def set_teacher(mode):
    """Teacher forward: fp, t (rounded), a core.mech_w mode, mlp-latent / attn-latent (that part latent, the rest
    rounded), or b0-rounded (latent, except block 0 rounded)."""
    set_bits(teacher, "t" if mode in LATENT_PART else "fp" if mode in ("b0-rounded", "sf") else mode,
             A8 and not (args.own_teacher and mode == "fp"))
    for n, m in teacher.named_modules():
        if mode in LATENT_PART and n.endswith(LATENT_PART[mode]):
            m.bits = "qk-rescaled" if mode == "attn-qk-rescaled" and n.endswith("qkv") else "fp"
        if mode == "b0-rounded" and isinstance(m, BitLinear) and n.startswith("enc.blocks.0."):
            m.bits = "t"


if teacher is not None:
    set_teacher(TMODE)
    object.__setattr__(model, "teacher", teacher)   # plain attribute: not a submodule, so not in model.parameters()
    model.set_teacher = set_teacher
if args.ste_clip:   # after the teacher copy: the student only
    for m in enc.modules():
        if isinstance(m, BitLinear):
            m.clip = True
if args.pq:   # after the teacher copy: the student only; own generator, so batches and masks match the other arms
    set_pq(enc, args.pq, bool(args.pq_norm))
    pq_gen = torch.Generator(dev).manual_seed(args.seed + 2)
if DUAL:   # the student only; flags set per pass
    set_pq(enc, 1.0, bool(args.pq_norm))
if args.split:   # the student only (instance attribute; the teacher copy keeps the class default 0)
    for m in enc.modules():
        if isinstance(m, BitLinear):
            m.split = args.split


def set_prec(tern):
    """--dual: the student's precision for the next forward; with --own_teacher, the teacher's too."""
    set_qflags(enc, tern)
    model.tern = tern
    if args.own_teacher:
        set_teacher("t" if tern else "fp")


PARAMS = [q for q in model.parameters() if q.requires_grad]   # --pcgrad: the vector g1, g2 live in
RMODS = [m for m in enc.modules() if isinstance(m, BitLinear)]   # --route, --line
ONE = args.alt or args.line   # one pass per step
S0 = cell_scale(RMODS)   # before resume: s at init
if args.line:   # the student only; the teacher's segment forward is bits "line"
    LMODS = RMODS + [m for m in teacher.modules() if isinstance(m, BitLinear)]
    for m in LMODS:
        m.register_buffer("alpha", torch.zeros((), device=dev), persistent=False)
    for m in RMODS:
        m.line = True
    line_gen = torch.Generator().manual_seed(args.seed + 5)
QW = {id(m.weight) for m in enc.modules() if isinstance(m, BitLinear)}
SFW = {n for n, q in model.online.named_parameters() if id(q) in QW} if args.teacher == "sf" else set()
if SFW:   # sf averages Q(w), so it starts from Q(w0)
    with torch.no_grad():
        sp = dict(model.online.named_parameters())
        for n, tq in teacher.named_parameters():
            if n in SFW:
                tq.copy_(quant_w(sp[n]))
named = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
QD = QW | {id(q) for n, q in named if n.endswith((".U", ".V"))}
opt = torch.optim.AdamW([
    {"params": [q for n, q in named if q.ndim > 1 and id(q) not in QD]},
    {"params": [q for n, q in named if id(q) in QD], "weight_decay": args.qwd},
    {"params": [q for n, q in named if q.ndim <= 1], "weight_decay": 0.0},
], lr=args.lr, betas=(0.9, args.beta2))
if args.compile:
    for m in [enc] + ([teacher["enc"]] if teacher is not None else []) + model.heads:
        m.compile(dynamic=False)   # static shapes, as BitDINO; inductor mis-handles the dynamic predictor


def cos_sched(step, base, final, warm=0, wstart=0.0):
    if step < warm:
        return wstart + (base - wstart) * step / warm
    t = (step - warm) / max(1, TOTAL - warm)
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * t))


@torch.no_grad()
def ema_update(m):
    sp = dict(model.online.named_parameters())
    for n, tq in teacher.named_parameters():
        tq.mul_(m).add_(quant_w(sp[n].detach()) if n in SFW else sp[n].detach(), alpha=1 - m)


@torch.no_grad()
def snapshot_codes(e):
    return [codes(m.weight) for m in e.modules() if isinstance(m, BitLinear)]


@torch.no_grad()
def wq_norm(e):
    """Mean over BitLinears of ||W||_F / ||Q(W)||_F: how far the latent weights reach past the ternary range."""
    r = [(m.weight.norm() / quant_w(m.weight).norm()).item() for m in e.modules() if isinstance(m, BitLinear)]
    return sum(r) / len(r)


@torch.no_grad()
def beyond_s(e):
    """Mean over BitLinears of the fraction of latent weights with |w| > s (absmean): out of the ternary range."""
    r = [(m.weight.abs() > m.weight.abs().mean().clamp(min=1e-5)).float().mean().item()
         for m in e.modules() if isinstance(m, BitLinear)]
    return sum(r) / len(r)


def flip_rate(a, b):
    return sum((x != y).sum().item() for x, y in zip(a, b)) / sum(x.numel() for x in a)


# ---------------- eval ----------------
@torch.no_grad()
def feats(e, X):
    """Encoder features, both readouts: {"cls": CLS token, "mean": mean of patch tokens}."""
    was = e.training
    e.eval()
    out = {"cls": [], "mean": []}
    for i in range(0, X.shape[0], 1024):
        with torch.autocast("cuda", torch.bfloat16):
            t = e(center(X[i : i + 1024], args.gres)).float()
        out["cls"].append(t[:, 0])
        out["mean"].append(t[:, 1:].mean(1))
    e.train(was)
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def teacher_probe():
    """On 2000 val images: RankMe of the teacher's targets before the method's own normalization, and how far the
    latent-forward teacher is from the rounded-forward one (cosine and norm ratio per target vector, latent/rounded),
    whichever of the two this arm trains with. Mechanism teachers also get tmode_cos / tmode_norm: their own forward
    against the rounded one."""
    x = center(Xva[:2000], args.gres)
    with torch.autocast("cuda", torch.bfloat16):
        tg = model.targets(x).float()
        r = dict(rankme_t=rankme(tg))
        if A8:
            if TMODE in ("fp", "t"):
                set_teacher("fp" if TMODE == "t" else "t")
                other = model.targets(x).float()
                lat, rnd = (tg, other) if TMODE == "fp" else (other, tg)
            else:
                set_teacher("fp")
                lat = model.targets(x).float()
                set_teacher("t")
                rnd = model.targets(x).float()
                r["tmode_cos"] = F.cosine_similarity(tg, rnd, dim=-1).mean().item()
                r["tmode_norm"] = (tg.norm(dim=-1) / rnd.norm(dim=-1).clamp_min(1e-6)).mean().item()
            set_teacher(TMODE)
            r["tmis_cos"] = F.cosine_similarity(lat, rnd, dim=-1).mean().item()
            r["tmis_norm"] = (lat.norm(dim=-1) / rnd.norm(dim=-1).clamp_min(1e-6)).mean().item()
    return r


@torch.no_grad()
def layer_mismatch(e, x, student):
    """Ternary vs full-precision forward of encoder e on x (centered images): cosine per token, averaged, of every block
    output (accumulated), and of every BitLinear's output given the same input (local: the ternary forward's input,
    the layer alone switched to full precision). Ternary = ternary weights + 8-bit activations. The student switches
    through its --dual flags (training mode), the teacher through bits / a8. Eager e.forward, so hooks see the blocks."""
    lins = [(n, m) for n, m in e.named_modules() if isinstance(m, (BitLinear, SwitchNorm))]
    saved = [(m.bits, m.a8, getattr(m, "qflag", None)) for _, m in lins]
    a8_of = {id(m): a8 for (_, m), (_, a8, _) in zip(lins, saved)}   # full precision keeps the network's own activations
    dprs = [b.dpr for b in e.blocks]
    was = e.training
    e.train(student)
    for b in e.blocks:
        b.dpr = 0.0

    def prec(m, tern):
        if student:
            m.qflag = QON if tern else QOFF
        else:
            m.bits, m.a8 = ("t", True) if tern else ("fp", a8_of[id(m)])

    def run(tern):
        for _, m in lins:
            prec(m, tern)
        outs, ins, louts = [], {}, {}
        hs = [b.register_forward_hook(lambda mod, i, o: outs.append(o.float())) for b in e.blocks]
        if tern:
            def keep(mod, i, o, n):   # returns None: a forward hook's return value would replace the output
                ins[n], louts[n] = i[0], o.float()
            hs += [m.register_forward_hook(lambda mod, i, o, n=n: keep(mod, i, o, n)) for n, m in lins]
        with torch.autocast("cuda", torch.bfloat16):
            e.forward(x)
        for h in hs:
            h.remove()
        return outs, ins, louts

    co = lambda a, b: F.cosine_similarity(a, b, dim=-1).mean().item()
    to, ins, louts = run(True)
    fo, _, _ = run(False)
    for (n, m), (bits, a8, _) in zip(lins, saved):   # back to ternary everywhere, then one layer at a time to fp
        prec(m, True)
    local = {}
    for n, m in lins:
        prec(m, False)
        with torch.autocast("cuda", torch.bfloat16):
            local[n] = co(m(ins[n]).float(), louts[n])
        prec(m, True)
    for (n, m), (bits, a8, qf) in zip(lins, saved):
        m.bits, m.a8 = bits, a8
        if qf is not None:
            m.qflag = qf
    for b, d in zip(e.blocks, dprs):
        b.dpr = d
    e.train(was)
    kind = lambda n: n.rsplit(".", 1)[-1]
    blk = lambda n: int(n.split("blocks.")[1].split(".")[0])
    return dict(block=[co(a, b) for a, b in zip(to, fo)],
                local={k: [local[n] for n, _ in sorted(((n, m) for n, m in lins if kind(n) == k), key=lambda nm: blk(nm[0]))]
                       for k in ("qkv", "proj", "fc1", "fc2")})


def layer_record(x):
    r = {}
    if DUAL or args.layer_probe:
        r["student"] = layer_mismatch(enc, x, True)
    if teacher is not None:
        r["teacher"] = layer_mismatch(teacher["enc"], x, False)
    return r


def evaluate(final=False):
    """k-NN for both readouts; knn_s / rankme_s / lin_s use the method's primary readout (M.POOL)."""
    ftr, fva = feats(enc, Xtr), feats(enc, Xva)
    r = {f"knn_{k}": knn(ftr[k], fva[k], Ytr, Yva) for k in ("cls", "mean")}
    r["knn_s"], r["rankme_s"] = r[f"knn_{M.POOL}"], rankme(fva[M.POOL])
    if final:
        r["lin_s"] = linear_probe(ftr[M.POOL], fva[M.POOL], Ytr, Yva)
    if teacher is not None:
        ttr, tva = feats(teacher["enc"], Xtr)[M.POOL], feats(teacher["enc"], Xva)[M.POOL]
        r["knn_t"] = knn(ttr, tva, Ytr, Yva)
        if final:
            r["lin_t"] = linear_probe(ttr, tva, Ytr, Yva)
        r.update(teacher_probe())
        # the ternary model you would publish: the teacher's averaged weights rounded, A8 (eval only)
        if TMODE == "t":
            r["knn_tq"], r["rankme_tq"] = r["knn_t"], rankme(tva)
        else:
            set_bits(teacher, "t", True)
            qtr, qva = feats(teacher["enc"], Xtr)[M.POOL], feats(teacher["enc"], Xva)[M.POOL]
            set_teacher(TMODE)
            r["knn_tq"], r["rankme_tq"] = knn(qtr, qva, Ytr, Yva), rankme(qva)
    if not QUANTIZED:   # full-precision student: its own weights rounded, A8 (eval only)
        set_bits(enc, "t", True)
        qtr, qva = feats(enc, Xtr)[M.POOL], feats(enc, Xva)[M.POOL]
        set_bits(enc, "fp", False)
        r["knn_sq"] = knn(qtr, qva, Ytr, Yva)
    return r


# ---------------- resume ----------------
CK = f"{RUN}/ckpt.pt"
start_ep = 0
NEW = not os.path.exists(CK)
if args.tckpt:   # eval mode: no drop path, BatchNorm with the running statistics, which stay as they are
    frozen = copy.deepcopy(model).eval().requires_grad_(False)
    set_bits(frozen, "fp", False)
    frozen.load_state_dict(torch.load(args.tckpt, map_location=dev)["model"])
    if args.compile:
        for m in (frozen.enc, frozen.proj):
            m.compile(dynamic=False)
    object.__setattr__(model, "frozen", frozen)   # plain attribute, as the teacher
if NEW and (args.init_tckpt or args.init_from):   # after the random init: same RNG stream as a random start
    model.load_state_dict(torch.load(args.tckpt or args.init_from, map_location=dev)["model"])
if not NEW or args.branch:
    ck = torch.load(args.branch if NEW else CK, map_location=dev)
    model.load_state_dict(ck["model"])
    if teacher is not None:
        teacher.load_state_dict(ck["teacher"])
    opt.load_state_dict(ck["opt"])
    start_ep = ck["epoch"] + 1
    torch.set_rng_state(ck["rng"].cpu())  # map_location moved these to the GPU; RNG states must be CPU byte tensors
    torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
    print("branched at epoch" if NEW else "resumed at epoch", start_ep, flush=True)
if NEW:
    with open(f"{RUN}/args.json", "w") as f:
        json.dump(dict(vars(args), train_dropped_dups=ndup), f, indent=1)
logf = open(f"{RUN}/log.jsonl", "a")


def log(d):
    print(json.dumps(d), flush=True)
    logf.write(json.dumps(d) + "\n")
    logf.flush()


def collapsed(recs):
    """Two evaluations from epoch 20 on with a constant target (t_std < 1e-3) or k-NN at chance (<= 2%)."""
    # one record per epoch: a crash between log() and the checkpoint makes the resumed run log that epoch again
    ev = [r for r in {r["ep"]: r for r in recs}.values() if "knn_s" in r and r["ep"] + 1 >= 20]
    bad = lambda r: r.get("t_std", 1.0) < 1e-3 or r["knn_s"] <= 2.0
    if len(ev) >= 2 and bad(ev[-1]) and bad(ev[-2]):
        return f"collapsed: epoch {ev[-2]['ep'] + 1} and {ev[-1]['ep'] + 1} have " + ", ".join(
            f"k-NN {r['knn_s']:.1f}%" + (f", t_std {r['t_std']:.2e}" if "t_std" in r else "") for r in ev[-2:])


if start_ep == 0 and not args.skip0:
    log(dict(ep=-1, **evaluate()))


# ---------------- train ----------------
if args.conflict_probe:   # no optimizer step, nothing written but the json; same batches for every probed run
    assert start_ep > 0, "--conflict_probe reads a trained checkpoint"
    names = {id(q): n for n, q in model.named_parameters()}
    g = torch.Generator(dev).manual_seed(123)
    per = {names[id(q)]: [] for q in PARAMS}
    tot = []
    for it in range(args.conflict_probe):
        xb = Xtr[torch.randint(0, N, (args.bs,), device=dev, generator=g)]
        set_qflags(enc, QUANTIZED)
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        gs = []
        for own in (True, False):
            if not own:
                torch.set_rng_state(rng[0])
                torch.cuda.set_rng_state(rng[1])
                set_qflags(enc, not QUANTIZED)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                l, _ = model.loss(xb, start_ep - 1, start_ep * IPE)
            l.backward()
            gs.append([q.grad.detach().clone() if q.grad is not None else torch.zeros_like(q) for q in PARAMS])
        rows = [torch.stack([(a * b).sum(), a.pow(2).sum(), b.pow(2).sum()]) for a, b in zip(*gs)]
        R = torch.stack(rows).double().cpu()
        for q, (d, n1, n2) in zip(PARAMS, R.tolist()):
            per[names[id(q)]].append((d, n1, n2))
        d, n1, n2 = R.sum(0).tolist()
        tot.append((d, n1, n2))
    opt.zero_grad(set_to_none=True)
    json.dump(dict(epoch=start_ep, batches=args.conflict_probe, total=tot, per=per), open(f"{RUN}/conflict_probe.json", "w"))
    print("conflict probe written", flush=True)
    raise SystemExit
@torch.no_grad()
def both_losses(x):
    """The method's loss on x with the student in its own precision, then in the other one: same crops, masks and
    targets (the second replays the first's draws); the RNG is put back, so the run's own stream is unchanged."""
    rng, out = (torch.get_rng_state(), torch.cuda.get_rng_state()), []
    for own in (True, False):
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])
        set_prec(QUANTIZED if own else not QUANTIZED)
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model.loss(x, max(start_ep, 1) - 1, step if "step" in globals() else start_ep * IPE)[0].float().item())
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    set_prec(QUANTIZED)
    return out


@torch.no_grad()
def four_losses(x):
    """--own_teacher: both student forwards against both teacher forwards, same crops, masks and drop path."""
    rng, out = (torch.get_rng_state(), torch.cuda.get_rng_state()), {}
    for s, tern in (("fp", False), ("t", True)):
        for k, mode in (("tfp", "fp"), ("tt", "t")):
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state(rng[1])
            set_qflags(enc, tern)
            model.tern = tern
            set_teacher(mode)
            with torch.autocast("cuda", torch.bfloat16):
                out[f"{s}_vs_{k}"] = model.loss(x, start_ep - 1, start_ep * IPE)[0].float().item()
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    set_prec(QUANTIZED)
    return out


if args.gap_probe and args.own_teacher:   # measurement only, from the checkpoint
    assert start_ep > 0, "--gap_probe reads a trained checkpoint"
    args.cross, args.dis_weight, args.tq_coarse = 0.0, 0, 0   # the four plain losses
    for m in RMODS:
        m.line = False
    torch.manual_seed(123)
    L = [four_losses(Xtr[torch.randint(0, N, (args.bs,), device=dev)]) for _ in range(args.gap_probe)]
    r = {k: [l[k] for l in L] for k in L[0]}
    json.dump(dict(epoch=start_ep, batches=args.gap_probe, own=r["fp_vs_tfp"], other=r["t_vs_tt"], **r),
              open(f"{RUN}/gap_probe.json", "w"))
    print("gap probe written", flush=True)
    raise SystemExit
if args.gap_probe:   # measurement only, from the checkpoint
    assert start_ep > 0, "--gap_probe reads a trained checkpoint"
    if not DUAL:   # runs trained without the flags: give the student its ternary / full-precision switch
        set_pq(enc, 1.0)
        for m in enc.modules():   # --split runs: whole-network precision for the measurement
            if isinstance(m, BitLinear):
                m.split = 0.0
    torch.manual_seed(123)
    L = [both_losses(Xtr[torch.randint(0, N, (args.bs,), device=dev)]) for _ in range(args.gap_probe)]
    json.dump(dict(epoch=start_ep, batches=args.gap_probe, own=[a for a, _ in L], other=[b for _, b in L]),
              open(f"{RUN}/gap_probe.json", "w"))
    print("gap probe written", flush=True)
    raise SystemExit
if args.layer_probe:   # measurement only, from the checkpoint
    assert start_ep > 0, "--layer_probe reads a trained checkpoint"
    if not DUAL:   # runs trained without the flags: give the student its ternary / full-precision switch
        set_pq(enc, 1.0)
        for m in enc.modules():   # --split runs: whole-network precision for the measurement
            if isinstance(m, BitLinear):
                m.split = 0.0
    json.dump(dict(epoch=start_ep, images=args.layer_probe, **layer_record(center(Xva[:args.layer_probe], args.gres))),
              open(f"{RUN}/layer_probe.json", "w"))
    print("layer probe written", flush=True)
    raise SystemExit
if args.gate == 1:   # fixed probe images: the drift signal changes only through the weights
    PROBE = center(Xtr[torch.randperm(N, generator=torch.Generator().manual_seed(7))[:64].to(dev)], args.gres)
    gate_gen = torch.Generator().manual_seed(args.seed + 3)
    EYE = torch.eye(64, dtype=torch.bool, device=dev)

    @torch.no_grad()
    def gate_p():
        """(JS / log 2 of the two precisions' neighbour distributions, token cosine between them)."""
        out = []
        with torch.autocast("cuda", torch.bfloat16):
            for tern in (True, False):
                set_qflags(enc, tern)
                out.append(enc(PROBE).float())
        z = [F.normalize(o[:, 1:].mean(1), dim=-1) for o in out]
        lp = [F.log_softmax((a @ a.T / 0.07).masked_fill(EYE, -1e9), dim=-1) for a in z]
        lm = torch.logsumexp(torch.stack(lp), 0) - math.log(2)
        js = 0.5 * sum((l.exp() * (l - lm)).masked_fill(EYE, 0).sum(-1) for l in lp).mean()
        return (js / math.log(2)).clamp(0, 1).item(), F.cosine_similarity(out[0], out[1], dim=-1).mean().item()
LAYER_X = center(Xva[:64], args.gres) if args.layer_log else None
stepf = open(f"{RUN}/steps.jsonl", "a")   # every 20 steps: loss, second loss, gate, ms per step (dashboard step charts)
recs = [json.loads(l) for l in open(f"{RUN}/log.jsonl") if l.strip()]
step = start_ep * IPE
prev = aux = torch.zeros((), device=dev)   # --alt, --line: the last value of the pass that isn't this step's
secs = []   # --secant
for ep in range(start_ep, min(args.epochs, args.stop_ep or args.epochs)):   # nothing to do if a kill came between the last checkpoint and DONE
    t0 = time.time()
    sc0 = snapshot_codes(enc) if A8 else None
    tc0 = snapshot_codes(teacher["enc"]) if A8 and teacher is not None else None
    perm = torch.randperm(N, device=dev)
    sums, nlog = {}, 0
    n_extra, drifts = 0, []
    t_prev = None   # ms_step spans only training steps: reset after each epoch's evaluation and checkpoint
    for it in range(IPE):
        lr = cos_sched(step, args.lr * args.bs / 256, 1e-6, args.warmup * IPE)
        wd = cos_sched(step, args.wd, args.wd_end)
        for i, g in enumerate(opt.param_groups):
            g["lr"] = lr
            if i == 0:
                g["weight_decay"] = wd
        if args.pq:
            draw_pq(enc, pq_gen)
        xb = Xtr[perm[it * args.bs : (it + 1) * args.bs]]
        run2, tern = True, bool(args.alt and step % 2)
        if args.gate == 1:
            gp, gc = gate_p()
            drifts.append((gp, gc))
            run2 = torch.rand((), generator=gate_gen).item() < gp
            n_extra += run2
        elif args.gate == 2:   # train the other precision when it is behind on the objective
            own_l, other_l = both_losses(Xtr[perm[it * args.bs : it * args.bs + 64]])
            drifts.append(other_l - own_l)
            run2 = other_l > own_l
            n_extra += run2
        if DUAL:   # the second pass replays the first one's random draws: same crops, masks and targets
            set_prec(QUANTIZED or tern or args.seq == 2)
            rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        if args.line:
            al = set_line(LMODS, line_gen)
            set_qflags(enc, al >= 0.5)
            set_bits(teacher, "line", al >= 0.5)
        with torch.autocast("cuda", torch.bfloat16):
            loss, ld = model.loss(xb, ep, step)
        obj = loss
        if args.low_mem:
            opt.zero_grad(set_to_none=True)
            loss.backward()
        if args.alt:   # this step's one pass; loss / aux keep meaning full-precision pass / ternary pass
            if tern:
                loss, aux, obj = prev, loss.detach(), args.dual * loss
            prev = loss.detach()
            ld = dict(ld, loss_aux=aux)
            set_prec(QUANTIZED)
        if args.line:
            if not prev:   # first logged value of a run
                prev = aux = loss.detach()
            prev, aux = loss.detach() if al == 0 else prev, loss.detach() if al == 1 else aux
            loss, ld = prev, dict(ld, loss_aux=aux)
            set_prec(QUANTIZED)
        if args.seq:   # Gauss-Seidel: the second pass sees the first one's step
            opt.zero_grad(set_to_none=True)
            (args.dual * loss if args.seq == 2 else loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        if args.pcgrad:   # backward per pass: the first graph is freed before the second forward
            opt.zero_grad(set_to_none=True)
            loss.backward()
            g1 = [q.grad if q.grad is not None else torch.zeros_like(q) for q in PARAMS]
            opt.zero_grad(set_to_none=True)
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state(rng[1])
            set_qflags(enc, not QUANTIZED)
            with torch.autocast("cuda", torch.bfloat16):
                aux, _ = model.loss(xb, ep, step)
            aux.backward()
            g2 = [q.grad if q.grad is not None else torch.zeros_like(q) for q in PARAMS]
            dot = sum((a * b).sum() for a, b in zip(g1, g2))
            n1, n2 = sum(a.pow(2).sum() for a in g1), sum(b.pow(2).sum() for b in g2)
            coef = dot.clamp(max=0) / (n1 + 1e-20)   # no host sync: 0 when the gradients agree
            for q, a, b in zip(PARAMS, g1, g2):
                q.grad = a + b - coef * a
            n2p = (n2 - 2 * coef * dot + coef ** 2 * n1).clamp(min=0)
            ld = dict(ld, loss_aux=aux.detach(), pc_cos=dot / (n1 * n2).sqrt().clamp(min=1e-20),
                      pc_conflict=(dot < 0).float(), pc_kept=(n2p / n2.clamp(min=1e-20)).sqrt())
        elif args.dual and run2 and not ONE:
            xa = xb
            if args.dual_frac < 1:   # sub-batch second pass: own draws for these images, the run's stream moves on
                xa = xb[: round(args.dual_frac * args.bs)]
            elif args.pass_views:   # own draws, from the step alone so resume holds; put back after, so the first pass's stream stays the bar's
                rng = torch.get_rng_state(), torch.cuda.get_rng_state()
                torch.manual_seed(args.seed + 7 + step)
            else:
                torch.set_rng_state(rng[0])
                torch.cuda.set_rng_state(rng[1])
            set_prec(not QUANTIZED and args.seq != 2)
            with torch.autocast("cuda", torch.bfloat16):
                aux, _ = model.loss(xa, ep, step)
            set_prec(QUANTIZED)
            if args.pass_views:
                torch.set_rng_state(rng[0])
                torch.cuda.set_rng_state(rng[1])
            if args.low_mem:
                (args.dual * aux).backward()
            obj = aux if args.seq == 2 else args.dual * aux if args.seq else loss + args.dual * aux
            if args.seq == 2:   # loss / aux keep meaning full-precision pass / ternary pass
                loss, aux = aux, loss
            if not args.gate:   # gated: not every logged step has it, so no epoch average
                ld = dict(ld, loss_aux=aux.detach())
        if not args.pcgrad and not args.low_mem:
            opt.zero_grad(set_to_none=True)
            if args.route:
                routed_backward(RMODS, None if tern else loss, obj if tern else None if args.alt else args.dual * aux,
                                args.route, args.band)
            elif args.secant:
                secs.append(secant_backward(RMODS, loss, args.dual * aux, args.dual))
            else:
                obj.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        if args.latent_clamp:
            clamp_latent(args.latent_clamp)
        if teacher is not None:
            mom = 1 - (1 - args.mom) * (math.cos(math.pi * step / TOTAL) + 1) / 2   # BitDINO's schedule, 0.996 -> 1
            ema_update(mom)
        if it % 20 == bool(ONE):   # --alt: at it % 20 == 1 both passes have run this epoch
            nlog += 1
            for k, v in dict(loss=loss.detach(), **ld).items():
                sums[k] = sums.get(k, 0.0) + float(v)
            if not math.isfinite(sums["loss"]):
                raise SystemExit(f"non-finite loss at epoch {ep} iteration {it}")
            if args.secant:
                with open(f"{RUN}/secant.jsonl", "a") as f:
                    f.writelines(json.dumps(r) + "\n" for r in torch.stack(secs).tolist())
                secs.clear()
            now, srec = time.time(), dict(step=step, ep=ep, loss_step=float(loss))
            if t_prev is not None:
                srec["ms_step"] = 1000 * (now - t_prev[0]) / (step - t_prev[1])
            t_prev = (now, step)
            if DUAL and (args.pcgrad or (args.dual and run2)):   # --alt, --line: the ternary pass's last value
                srec["loss_aux_step"] = float(aux)
            if args.gate == 1:
                srec["gate_p_step"] = gp
            elif args.gate == 2:
                srec["gate_gap_step"] = drifts[-1]
            stepf.write(json.dumps(srec) + "\n")
            stepf.flush()
            with open(f"{RUN}/progress.tmp", "w") as f:
                json.dump(dict(ep=ep, it=it, ipe=IPE, epochs=args.epochs, t=time.time()), f)
            os.replace(f"{RUN}/progress.tmp", f"{RUN}/progress.json")
        step += 1
        if args.max_steps and step == args.max_steps // 3:
            torch.cuda.synchronize()
            tb = time.time()
        if args.max_steps and step >= args.max_steps:
            torch.cuda.synchronize()
            dt = (time.time() - tb) / (step - args.max_steps // 3)
            print(f"bench: {dt * 1000:.0f} ms/step -> {dt * IPE:.1f}s/epoch, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            raise SystemExit
    rec = dict(ep=ep, **{k: v / nlog for k, v in sums.items()}, lr=lr, sec=round(time.time() - t0, 1))
    if teacher is not None:
        rec["mom"] = mom
    if args.gate:
        rec["extra_share"] = n_extra / IPE
        if args.gate == 1:
            rec["gate_p"] = sum(d[0] for d in drifts) / len(drifts)
            rec["smis_cos"] = sum(d[1] for d in drifts) / len(drifts)
        else:
            rec["gate_gap"] = sum(drifts) / len(drifts)
    if args.route:
        rec["band_frac"] = band_share(RMODS, args.band)
    if args.own_teacher:
        rec.update(cell_log(RMODS, S0))
    if args.fp_lora:
        rw, rq = lora_rel(enc, BitLinear)
        rec["uv_rel_w"], rec["uv_rel_q"] = sum(rw) / len(rw), sum(rq) / len(rq)
        with open(f"{RUN}/uv_rel.jsonl", "a") as f:
            f.write(json.dumps(dict(ep=ep, uv_rel_w=rw, uv_rel_q=rq)) + "\n")
    if args.layer_log:
        with open(f"{RUN}/layers.jsonl", "a") as f:
            f.write(json.dumps(dict(ep=ep, **layer_record(LAYER_X))) + "\n")
    if A8:
        rec["flip_s"] = flip_rate(sc0, snapshot_codes(enc))
        rec["wq_norm"] = wq_norm(enc)
        rec["beyond_s"] = beyond_s(enc)
        if tc0 is not None:
            rec["flip_t"] = flip_rate(tc0, snapshot_codes(teacher["enc"]))
    final = ep == args.epochs - 1
    if final or (ep + 1) % args.eval_every == 0:
        rec.update(evaluate(final))
    log(rec)
    recs.append(rec)
    torch.save(dict(model=model.state_dict(), teacher=teacher.state_dict() if teacher is not None else None,
                    opt=opt.state_dict(), epoch=ep, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
               CK + ".tmp")
    os.replace(CK + ".tmp", CK)
    why = collapsed(recs)
    if why:
        open(f"{RUN}/CUT_AT", "w").write(str(ep + 1))
        open(f"{RUN}/CUT_REASON", "w").write(why + "\n")
        open(f"{RUN}/DONE", "w").close()
        print("CUT", why, flush=True)
        raise SystemExit
    if args.stop_ep and ep + 1 >= args.stop_ep:
        break
open(f"{RUN}/DONE", "w").close()
