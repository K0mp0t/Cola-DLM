"""
Train Cola-DLM DiT from scratch on ClimbMix-400B data.

Freezes a pretrained VAE, randomly initializes a DiT, and trains it using
flow matching with the 2L trick. Supports two optimizer modes:

  --optimizer=muon  (default)
      Muon for matrix params + AdamW for scalars (nanochat-style).
      DistMuonAdamW handles gradient sync — no DDP wrapper.

  --optimizer=adamw
      Standard AdamW for all params (Cola paper-style).
      Uses DDP wrapper for gradient sync.

Single-GPU:
    torchrun --standalone --nproc_per_node=1 scripts/cola_pretrain_custom_vae.py --run=my_run

Multi-GPU:
    torchrun --standalone --nproc_per_node=8 scripts/cola_pretrain_custom_vae.py --run=my_run
"""

import argparse
import json
import math
import os
import random
import time
import socket
from contextlib import nullcontext

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from tokenizers import Tokenizer
import torch
import torch.distributed as dist
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Cola-DLM Train DiT from Scratch")
# Model architecture
parser.add_argument("--dit-num-layers", type=int, default=24)
parser.add_argument("--dit-txt-dim", type=int, default=2048)
parser.add_argument("--dit-heads", type=int, default=16)
parser.add_argument("--dit-head-dim", type=int, default=128)
parser.add_argument("--dit-expand-ratio", type=int, default=4)
parser.add_argument("--dit-block-size", type=int, default=16)
# VAE (frozen, pretrained)
parser.add_argument("--vae-path", type=str, default="hf_models/custom_lc_vae_fineweb")
parser.add_argument("--tokenizer-path", type=str, default="hf_models/tokenizer.json")
# Output
parser.add_argument("--output-dir", type=str, default="cola_pretrain_checkpoints")
parser.add_argument("--run", type=str, default="dummy")
# Training horizon
parser.add_argument("--num-iterations", type=int, default=-1, help="-1 = auto from target-param-data-ratio")
parser.add_argument("--target-param-data-ratio", type=float, default=12,
                    help="Tokens-to-params ratio (Chinchilla=20)")
# Batch
parser.add_argument("--device-batch-size", type=int, default=4)
parser.add_argument("--total-batch-size", type=int, default=-1, help="-1 = auto from scaling law")
parser.add_argument("--max-seq-len", type=int, default=512)
# Optimizer
parser.add_argument("--optimizer", type=str, default="adamw", choices=["muon", "adamw"],
                    help="'muon': nanochat-style Muon+AdamW. 'adamw': paper-style AdamW.")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="Muon LR for 2D params")
parser.add_argument("--scalar-lr", type=float, default=0.3, help="AdamW LR for 1D/scalar params")
parser.add_argument("--adamw-lr", type=float, default=1.5e-4, help="AdamW mode: peak LR")
parser.add_argument("--adamw-warmup-steps", type=int, default=200, help="AdamW mode: warmup steps")
parser.add_argument("--weight-decay", type=float, default=0.28, help="Muon weight decay (AdamW mode: 0.01)")
parser.add_argument("--grad-clip", type=float, default=0.0,
                    help="Gradient norm clip (0 = disabled). Muon default: 0. AdamW default: 1.0.")
# Schedule
parser.add_argument("--warmup-steps", type=int, default=40)
parser.add_argument("--warmdown-ratio", type=float, default=0.65)
parser.add_argument("--final-lr-frac", type=float, default=0.05)
# Flow matching
parser.add_argument("--timestep-dist", type=str, default="logit_normal", choices=["logit_normal", "uniform"])
parser.add_argument("--logit-normal-loc", type=float, default=1.0)
parser.add_argument("--logit-normal-scale", type=float, default=1.0)
parser.add_argument("--T", type=float, default=1000.0)
# VAE
parser.add_argument("--vae-mode", type=str, default="sample", choices=["sample", "mode"])
# Block size randomization
parser.add_argument("--block-size-probs", type=str, default=None)
# Simulated prompt-response blocks
parser.add_argument("--prompt-block-prob", type=float, default=0.05)
# Eval / Save
parser.add_argument("--eval-every", type=int, default=250, help="-1 = disable")
parser.add_argument("--eval-steps", type=int, default=20)
parser.add_argument("--save-every", type=int, default=1000, help="-1 = save only at end")
parser.add_argument("--val-guidance-scale", type=float, default=7.0)
parser.add_argument("--val-timesteps", type=int, default=16)
# Data
parser.add_argument("--data-dir", type=str, default="cache_nanochat/base_data_climbmix")
parser.add_argument("--val-nwp-data-dirs", type=str, default=list(), nargs="*")
parser.add_argument("--val-data-filepaths", type=str, default=list(), nargs="*")
# Attention backend
parser.add_argument("--attn-backend", type=str, default="naive", choices=["naive", "sdpa", "flex"],
                    help="Attention backend: 'naive' (manual matmul), 'sdpa' (PyTorch SDPA), 'flex' (FlexAttention)")
parser.add_argument("--max-padded-tail-len", type=int, default=0)
parser.add_argument("--vae-sample-max-std-context", type=float, default=1)
parser.add_argument("--vae-sample-max-std-target", type=float, default=1)
args = parser.parse_args()

# ---------------------------------------------------------------------------
# DDP / device init
# ---------------------------------------------------------------------------

hostname = socket.gethostname()
if "RANK" in os.environ:
    dist.init_process_group(backend="nccl")
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{ddp_local_rank}")
    torch.cuda.set_device(device)
else:
    ddp_rank, ddp_local_rank, ddp_world_size = 0, 0, 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
master_process = ddp_rank == 0


def print0(*a, **kw):
    if master_process:
        print(*a, **kw, flush=True)


# ---------------------------------------------------------------------------
# wandb
# ---------------------------------------------------------------------------
if args.run == "dummy" or not master_process:
    class _DummyWandb:
        def log(self, *a, **kw): pass
    wandb_run = _DummyWandb()
else:
    import wandb
    wandb_run = wandb.init(project="cola-pretrain", name=args.run, config=vars(args))

# ---------------------------------------------------------------------------
# Load VAE (frozen) and build DiT from scratch
# ---------------------------------------------------------------------------
from cola_dlm import ColaTextVAEModel, ColaDiTModel
from cola_dlm.modeling_custom_vae import CustomTextVAEModel
from cola_dlm.configuration_cola_dit import ColaDiTConfig
from cola_dlm.attention_utils import create_2l_block_causal_mask
from cola_dlm.inference_bidirectional_vae import sample_with_strategies, generate_task_repaint_inference
from cola_dlm.eval_utils import get_score

attn_backend = args.attn_backend
if attn_backend != "naive":
    from cola_dlm.modeling_cola_dit import set_attn_backend
    set_attn_backend(attn_backend)
    print0(f"Attention backend: {attn_backend}")
if attn_backend == "flex":
    from cola_dlm.attention_utils import create_2l_flex_block_mask

print0("Loading VAE...")
vae = CustomTextVAEModel.from_pretrained(args.vae_path).to(device).eval()
for p in vae.parameters():
    p.requires_grad_(False)

print0("Initializing DiT from scratch...")
dit_config = ColaDiTConfig(
    txt_in_channels=vae.config.latent_dim,
    txt_out_channels=vae.config.latent_dim,
    txt_dim=args.dit_heads * args.dit_head_dim,
    emb_dim=args.dit_heads * args.dit_head_dim,
    heads=args.dit_heads,
    head_dim=args.dit_head_dim,
    expand_ratio=args.dit_expand_ratio,
    num_layers=args.dit_num_layers,
    patch_size=1,
    block_size=args.dit_block_size,
)
dit = ColaDiTModel(dit_config).to(device).train()

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

default_block_size = dit.block_size
latent_dim = vae.config.latent_dim
T = args.T

assert vae.patch_size == 1

# Block size config
n_candidates = int(math.log2(default_block_size)) + 1
BLOCK_SIZES = [2 ** i for i in range(n_candidates)]
if args.block_size_probs is not None:
    BLOCK_SIZE_PROBS = [float(x) for x in args.block_size_probs.split(",")]
else:
    BLOCK_SIZE_PROBS = [0.0] * (n_candidates - 1) + [1.0]
assert len(BLOCK_SIZE_PROBS) == n_candidates
assert abs(sum(BLOCK_SIZE_PROBS) - 1.0) < 1e-6

num_params = sum(p.numel() for p in dit.parameters())
print0(f"DiT: {num_params:,} params (random init), block_size={default_block_size}")
print0(f"Training block sizes: {dict(zip(BLOCK_SIZES, BLOCK_SIZE_PROBS))}")
print0(f"VAE: {sum(p.numel() for p in vae.parameters()):,} params (frozen)")
print0(f"VAE mode: {args.vae_mode} ({args.vae_sample_max_std_context:.2f}, {args.vae_sample_max_std_target:.2f})")

# ---------------------------------------------------------------------------
# Batch size and training horizon auto-computation
# ---------------------------------------------------------------------------
# Reference calibration from nanochat d12 (Power Lines paper: Bopt ∝ D^0.383)
D12_SCALING_PARAMS = 110_100_912  # nanochat d12 transformer_matrices + lm_head
B_REF = 2 ** 19  # optimal batch size at d12 (~524K tokens)
target_tokens = int(args.target_param_data_ratio * num_params)

if args.total_batch_size == -1:
    D_REF = args.target_param_data_ratio * D12_SCALING_PARAMS
    predicted = B_REF * (target_tokens / D_REF) ** 0.383
    total_batch_tokens = 2 ** round(math.log2(predicted))
else:
    total_batch_tokens = args.total_batch_size

total_batch_sequences = total_batch_tokens // args.max_seq_len
world_tokens_per_fwd = args.device_batch_size * args.max_seq_len * ddp_world_size
grad_accum_steps = max(1, total_batch_tokens // world_tokens_per_fwd)
effective_batch_tokens = world_tokens_per_fwd * grad_accum_steps

if args.num_iterations > 0:
    num_iterations = args.num_iterations
else:
    num_iterations = target_tokens // effective_batch_tokens
    print0(f"Auto training horizon: {target_tokens:,} tokens / {effective_batch_tokens:,} tokens/step = {num_iterations} iterations")

print0(f"Batch: {args.device_batch_size} x {grad_accum_steps} accum x {ddp_world_size} GPUs = {effective_batch_tokens:,} tokens/step")

# ---------------------------------------------------------------------------
# Optimizer setup
# ---------------------------------------------------------------------------
orig_dit = dit
use_muon = args.optimizer == "muon"

if use_muon:
    from cola_dlm.optim import MuonAdamW, DistMuonAdamW

    # LR batch scaling (nanochat: η ∝ √(B/B_ref))
    batch_lr_scale = (effective_batch_tokens / B_REF) ** 0.5

    # Weight decay scaling via T_epoch framework
    D_REF_wd = args.target_param_data_ratio * D12_SCALING_PARAMS
    weight_decay_scaled = args.weight_decay * math.sqrt(effective_batch_tokens / B_REF) * (D_REF_wd / target_tokens)
    print0(f"Muon: batch_lr_scale={batch_lr_scale:.4f}, weight_decay_scaled={weight_decay_scaled:.6f}")

    muon_groups = {}
    adamw_params = []
    for name, p in dit.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2:
            s = p.shape
            if s not in muon_groups:
                muon_groups[s] = []
            muon_groups[s].append(p)
        else:
            adamw_params.append(p)

    param_groups = []
    if adamw_params:
        param_groups.append({
            "params": adamw_params,
            "kind": "adamw",
            "lr": args.scalar_lr * batch_lr_scale,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weight_decay": 0.0,
            "initial_lr": args.scalar_lr * batch_lr_scale,
        })
    for shape, params in muon_groups.items():
        param_groups.append({
            "params": params,
            "kind": "muon",
            "lr": args.matrix_lr * batch_lr_scale,
            "momentum": 0.95,
            "ns_steps": 5,
            "beta2": 0.9,
            "weight_decay": weight_decay_scaled,
            "initial_lr": args.matrix_lr * batch_lr_scale,
        })

    if ddp_world_size > 1:
        optimizer = DistMuonAdamW(param_groups)
        print0("Optimizer: DistMuonAdamW (no DDP wrapper)")
    else:
        optimizer = MuonAdamW(param_groups)
        print0("Optimizer: MuonAdamW (single GPU)")

else:
    # AdamW mode (Cola paper-style)
    wd = 0.01 if args.weight_decay == 0.28 else args.weight_decay
    optimizer = torch.optim.AdamW(
        dit.parameters(),
        lr=args.adamw_lr,
        betas=(0.9, 0.999),
        weight_decay=wd,
    )
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]

    if ddp_world_size > 1:
        dit = torch.nn.parallel.DistributedDataParallel(dit, device_ids=[ddp_local_rank])
    print0(f"Optimizer: AdamW (lr={args.adamw_lr}, wd={wd})")

    if args.grad_clip == 0.0:
        args.grad_clip = 1.0

# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------
def get_lr_multiplier(step):
    if use_muon:
        # Nanochat-style: warmup + constant + warmdown
        warmdown_iters = round(args.warmdown_ratio * num_iterations)
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        elif step <= num_iterations - warmdown_iters:
            return 1.0
        else:
            progress = (num_iterations - step) / warmdown_iters
            return progress * 1.0 + (1 - progress) * args.final_lr_frac
    else:
        # Cola paper-style: linear warmup + cosine decay
        warmup = args.adamw_warmup_steps
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(num_iterations - warmup, 1)
        min_lr_frac = 1e-5 / args.adamw_lr
        return min_lr_frac + 0.5 * (1 - min_lr_frac) * (1 + math.cos(math.pi * progress))


# Muon-specific schedules (nanochat base_train.py:372-386)
def get_muon_momentum(step):
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if step < 400:
        frac = step / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif step >= warmdown_start:
        progress = (step - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    return 0.97


def get_weight_decay_schedule(step):
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * step / num_iterations))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
from cola_dlm.dataloader import pretrain_data_loader

PAD_TOKEN_ID = 100277
tokenizer = Tokenizer.from_file(args.tokenizer_path)

print0("Initializing data loader...")
data_dir = os.path.abspath(args.data_dir)
train_loader = pretrain_data_loader(
    args.tokenizer_path, data_dir, args.device_batch_size, args.max_seq_len,
    split="train", device=device, bos_token_id=100257
)

val_loader = pretrain_data_loader(
    args.tokenizer_path, data_dir, args.device_batch_size, args.max_seq_len,
    split="val", device=device, bos_token_id=100257
)

additional_val_loaders = dict()
for val_data_dir in args.val_nwp_data_dirs:
    basename = os.path.basename(val_data_dir)
    if basename.startswith('val'):
        basename = os.path.basename(os.path.dirname(val_data_dir))
    print0(f'adding an additional val dataloader from {val_data_dir} with name {basename}')
    additional_val_loaders[basename] = pretrain_data_loader(args.tokenizer_path, val_data_dir, args.device_batch_size, args.max_seq_len, 
        split="val", device=device, bos_token_id=100257)


additional_val_data = dict()
for val_data_filepath in args.val_data_filepaths:
    task_name = os.path.basename(val_data_filepath).split('.')[0]

    print0(f'adding an additional val data source from {val_data_filepath} with name {task_name}')

    val_data = list()
    with open(val_data_filepath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                val_data.append(json.loads(line))
            if len(val_data) >= args.eval_steps * args.device_batch_size * ddp_world_size:
                break
    val_data = val_data[ddp_rank::ddp_world_size]
    additional_val_data[task_name] = val_data

# ---------------------------------------------------------------------------
# Block size sampling
# ---------------------------------------------------------------------------
def sample_block_size():
    return BLOCK_SIZES[torch.multinomial(torch.tensor(BLOCK_SIZE_PROBS), 1).item()]


# ---------------------------------------------------------------------------
# Noisy copy construction
# ---------------------------------------------------------------------------
def build_noisy_sample_pretrain(z_0_context, z_0_target, t_val, z_1, sample_block_size, unpadded_len=None):
    L = z_0_context.shape[0]
    z_noisy = (1 - t_val) * z_0_context + t_val * z_1
    loss_mask = torch.ones(L, device=z_0_context.device)
    ts_noisy = torch.full((L,), t_val * T, device=z_0_context.device)
    target = z_1 - z_0_target

    if unpadded_len is not None and unpadded_len < L:
        loss_mask[unpadded_len:] = 0.0

    if args.prompt_block_prob > 0:
        for blk_start in range(0, L, sample_block_size):
            blk_end = min(blk_start + sample_block_size, L)
            blk_len = blk_end - blk_start
            if blk_len <= 1:
                continue
            if random.random() < args.prompt_block_prob:
                split = random.randint(1, blk_len - 1)
                s = slice(blk_start, blk_start + split)
                z_noisy[s] = z_0_context[s]
                ts_noisy[s] = 0.0
                loss_mask[s] = 0.0

    return z_noisy, loss_mask, target, ts_noisy


# ---------------------------------------------------------------------------
# Timestep sampling
# ---------------------------------------------------------------------------
def sample_timestep(batch_size):
    if args.timestep_dist == "uniform":
        return torch.rand(batch_size, device=device)
    u = torch.randn(batch_size, device=device)
    return torch.sigmoid(args.logit_normal_loc + args.logit_normal_scale * u)


# ---------------------------------------------------------------------------
# Prepare batch
# ---------------------------------------------------------------------------


def prepare_batch(inputs, max_padded_tail_len=16):
    B = inputs.shape[0]

    batch = []
    for i in range(B):
        bs = sample_block_size() * vae.sequence_compression_ratio
        token_row = inputs[i]
        L = token_row.shape[0]

        if max_padded_tail_len > 0:
            num_blocks = int(L // bs) + (L % bs != 0)
            block_paddings = torch.randint(0, max_padded_tail_len, (num_blocks,))
            token_row = token_row[block_paddings.sum():]

            blocks = torch.full((num_blocks, bs), fill_value=PAD_TOKEN_ID, dtype=torch.long, device=device)
            last_idx = 0
            for i, block_padding in enumerate(block_paddings):
                non_padding_tokens = bs - block_padding
                blocks[i, :non_padding_tokens] = token_row[last_idx: last_idx + non_padding_tokens]

                last_idx += non_padding_tokens

        else:
            pad_len = (bs - L % bs) % bs
            blocks = [F.pad(token_row, (0, pad_len), value=PAD_TOKEN_ID)]

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            enc = vae.encode(blocks)

            # debug
            # blocks_rec, _, _ = vae(torch.stack(blocks))
            # print(F.cross_entropy(blocks_rec.permute(0, 2, 1), torch.stack(blocks)))
        if args.vae_mode == 'sample' and enc.latent_dists is not None:
            z_0_context = torch.cat([e.sample(args.vae_sample_max_std_context).float() for e in enc.latent_dists], dim=0)
            z_0_target = torch.cat([e.sample(args.vae_sample_max_std_target).float() for e in enc.latent_dists], dim=0)
        else:
            z_0_context = torch.cat([e.float() for e in enc.latents_list], dim=0)
            z_0_target = torch.cat([e.float() for e in enc.latents_list], dim=0)

        z_0_context = (z_0_context - vae.shifting_factor) * vae.scaling_factor
        z_0_target = (z_0_target - vae.shifting_factor) * vae.scaling_factor
        batch.append((z_0_context, z_0_target, z_0_context.shape[0], bs, L))
    return batch

# ---------------------------------------------------------------------------
# Flow matching step
# ---------------------------------------------------------------------------
def flow_matching_step(dit_model, batch):
    B = len(batch)
    t = sample_timestep(B)

    extended_list = []
    target_list = []
    mask_list = []
    seq_lens = []
    block_sizes_list = []
    k_pos_list = []
    q_pos_list = []
    ts_list = []

    noisy_first = (attn_backend == "flex")

    for i, (z_0_context, z_0_target, L, bs, unpadded_len) in enumerate(batch):
        z_1 = torch.randn_like(z_0_context)
        z_noisy, loss_mask, target_vel, ts_noisy = build_noisy_sample_pretrain(
            z_0_context, z_0_target, t[i].item(), z_1, bs, unpadded_len=unpadded_len,
        )

        if noisy_first:
            # Fast-dLLM v2 layout: [xt(noisy) | x0(clean)]
            extended_list.append(torch.cat([z_noisy, z_0_context.detach()], dim=0))
            ts_list.append(torch.cat([ts_noisy, torch.zeros(L, device=device)]))
        else:
            # Cola layout: [x0(clean) | xt(noisy)]
            extended_list.append(torch.cat([z_0_context.detach(), z_noisy], dim=0))
            ts_list.append(torch.cat([torch.zeros(L, device=device), ts_noisy]))

        target_list.append(target_vel)
        mask_list.append(loss_mask)
        seq_lens.append(L)
        block_sizes_list.append(bs)

        positions = torch.arange(L, device=device)
        k_pos_list.append(torch.cat([positions, positions]))
        q_pos_list.append(torch.cat([positions, positions]))

    txt = torch.cat(extended_list, dim=0)
    ext_lens = [2 * sl for sl in seq_lens]
    txt_shape = torch.tensor([[el] for el in ext_lens], dtype=torch.long, device=device)
    txt_q_shape = txt_shape.clone()

    k_position_ids = torch.cat(k_pos_list, dim=0)
    q_position_ids = torch.cat(q_pos_list, dim=0)
    timestep = torch.cat(ts_list, dim=0)

    if attn_backend == "flex":
        attn_mask = create_2l_flex_block_mask(
            txt_shape, txt_q_shape,
            seq_lens=seq_lens, block_size=block_sizes_list,
            device=device,
        )
    else:
        attn_mask = create_2l_block_causal_mask(
            txt_shape, txt_q_shape,
            seq_lens=seq_lens, block_size=block_sizes_list,
            dtype=torch.bfloat16, device=device,
        )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = dit_model(
            txt=txt.to(torch.bfloat16),
            txt_shape=txt_shape,
            txt_q_shape=txt_q_shape,
            timestep=timestep.to(torch.bfloat16),
            k_position_ids=k_position_ids,
            q_position_ids=q_position_ids,
            attn_mask_override=attn_mask,
        )

    # Extract predictions from the noisy copy
    pred_list = []
    offset = 0
    for i, sl in enumerate(seq_lens):
        sample_out = out.txt_sample[offset : offset + 2 * sl]
        if noisy_first:
            pred_list.append(sample_out[:sl])   # v2: noisy is first half
        else:
            pred_list.append(sample_out[sl:])   # Cola: noisy is second half
        offset += 2 * sl

    pred = torch.stack(pred_list, dim=0).float()
    target = torch.stack(target_list, dim=0)
    loss_mask = torch.stack(mask_list, dim=0)

    error = ((pred - target) ** 2).mean(dim=-1)
    num_masked = loss_mask.sum().clamp(min=1.0)
    loss = (error * loss_mask).sum() / num_masked

    target_energy = target.square().mean(dim=-1)
    # relative_error = ((error * loss_mask).sum() / (target_energy * loss_mask).sum().clamp_min(1e-8))

    relative_errors = ((error * loss_mask).sum(-1) / (target_energy * loss_mask).sum(-1).clamp_min(1e-8))

    return loss, relative_errors, t


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(dit_model, eval_steps):
    dit_model.eval()
    losses = []
    relative_errors = []
    relative_errors_bins = [list() for _ in range(10)]
    for _ in range(eval_steps):
        inputs, _, _ = next(val_loader)
        batch = prepare_batch(inputs, 0)

        loss, relative_errors_, ts = flow_matching_step(dit_model, batch)
        relative_error = relative_errors_.mean()
        losses.append(loss.item())
        relative_errors.append(relative_error.item())

        for re, t in zip(relative_errors_, ts):
            relative_errors_bins[int(t * 10)].append(re)

    relative_error_binsizes = torch.as_tensor([len(e) for e in relative_errors_bins]).to(device)
    relative_errors_bins = torch.as_tensor([torch.as_tensor(e).sum() for e in relative_errors_bins]).to(device)

    dit_model.train()
    avg_loss = sum(losses) / len(losses)
    avg_relative_error = sum(relative_errors) / len(relative_errors)
    if ddp_world_size > 1:
        loss_tensor = torch.tensor([avg_loss], device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
        avg_loss = loss_tensor.item()

        relative_error_tensor = torch.tensor([avg_relative_error], device=device)
        dist.all_reduce(relative_error_tensor, op=dist.ReduceOp.AVG)
        avg_relative_error = relative_error_tensor.item()

        dist.all_reduce(relative_errors_bins, op=dist.ReduceOp.SUM)
        dist.all_reduce(relative_error_binsizes, op=dist.ReduceOp.SUM)

    relative_errors_bins = relative_errors_bins / relative_error_binsizes.clamp_min(1)
    
    return avg_loss, avg_relative_error, relative_errors_bins.tolist()


def extended_evaluate_nwp(dit_ddp, vae, val_loader, eval_steps):
    if ddp_world_size > 1:
        dit = dit_ddp.module
    else:
        dit = dit_ddp

    dit.eval()

    accs = list()

    for i, batch in enumerate(val_loader):
        if i >= eval_steps:
            break

        target_tokens, pred_tokens = extended_evaluate_batch_nwp(batch, dit, vae)
        accs.append(target_tokens[:, 0] == pred_tokens[:, 0])

    accs = torch.cat(accs)

    dit.train()

    acc = accs.float().mean()
    if ddp_world_size > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.AVG)

    return acc.item()


def extended_evaluate_batch_nwp(batch, dit, vae):
    inputs, targets, _ = batch

    block_size = dit.block_size

    if hasattr(vae, "sequence_compression_ratio"):
        patch_size = vae.sequence_compression_ratio
    elif hasattr(vae, "patch_size"):
        patch_size = vae.patch_size
    else:
        patch_size = 1

    chunk_size = block_size * patch_size
    
    batch_size = inputs.shape[0]
    num_blocks = inputs.shape[1] // chunk_size
    
    input_blocks = inputs[:, :-chunk_size]
    target_blocks = inputs[:, -chunk_size:]
    
    target_tokens = target_blocks.clone()

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.no_grad():
        encoded_input_blocks = torch.stack(vae.encode(input_blocks).latents_list)

    latent_size = encoded_input_blocks.shape[-1]
    
    txt_prefix = encoded_input_blocks.view(batch_size, -1, latent_size)
    
    txt_shape_prefix = torch.as_tensor([e.shape[0] for e in txt_prefix], device=device).unsqueeze(1)
    
    txt_prefix = txt_prefix.reshape(-1, txt_prefix.shape[-1])
    ts_prefix = torch.zeros(txt_prefix.shape[0], device=device, dtype=torch.bfloat16)
    
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.no_grad():
        _ = dit(
            txt=txt_prefix,
            txt_shape=txt_shape_prefix,
            txt_q_shape=txt_shape_prefix,
            timestep=ts_prefix,
            update_kv=True,
            use_kv_cache=True,
        )
        
    per_sample_seed_env = os.environ.get("COLA_INFER_PER_SAMPLE_NOISE_SEED", "189833").strip()
    base_seed = int(per_sample_seed_env)
    noise_3d = torch.empty(batch_size, block_size, latent_size, device=device)
    for b in range(batch_size):
        sid = b
        if sid is None:
            sid = b
        try:
            sid_int = int(sid)
        except (TypeError, ValueError):
            import zlib

            sid_int = zlib.crc32(str(sid).encode("utf-8")) & 0xFFFFFFFF
        g = torch.Generator(device=device)
        g.manual_seed(base_seed + sid_int * 1_000)
        noise_3d[b] = torch.randn(block_size, latent_size, device=device, generator=g)
    txt_z0 = noise_3d.view(batch_size * block_size, latent_size)
    
    txt_shape_cum = txt_shape_prefix + dit.block_size
    txt_q_shape = torch.full((batch_size, 1), fill_value=dit.block_size, dtype=torch.long, device=device)
    
    # target_velocity = txt_z0 - targets.reshape(txt_z0.shape)
    txt = txt_z0.clone()

    denoising_step = 0

    cfg_scale_first_block = (
        torch.tensor(
            [args.val_guidance_scale if p.shape[0] > 0 else 1.0 for p in input_blocks],
            device=device,
            dtype=torch.bfloat16,
        )
        .repeat_interleave(block_size)
        .unsqueeze(-1)
    )

    dt = 1 / args.val_timesteps
    
    for timestep_num in range(args.val_timesteps):
        t_curr = T * (1 - (timestep_num / args.val_timesteps))
        t_next = T * (1 - ((timestep_num + 1) / args.val_timesteps))

        if isinstance(t_curr, float) or (torch.is_tensor(t_curr) and len(t_curr.shape) == 0):
            ts_batch = torch.full((txt.shape[0],), t_curr, device=device)
        elif torch.is_tensor(t_curr) and len(t_curr.shape) == 1:
            ts_batch = torch.empty((batch_size, dit.block_size), device=device)
            for i, t_curr_ in enumerate(t_curr):
                ts_batch[i] = t_curr_
            ts_batch = ts_batch.reshape(-1)
        else:
            raise NotImplementedError()
        
        txt_bf16 = txt.to(torch.bfloat16)
        ts_bf16 = ts_batch.to(torch.bfloat16)
        
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.no_grad():
            drift_cond = dit(
                txt=txt_bf16,
                txt_shape=txt_shape_cum,
                txt_q_shape=txt_q_shape,
                timestep=ts_bf16,
                update_kv=False,
                use_kv_cache=True,
            ).txt_sample
    
            drift_uncond = dit(
                txt=txt_bf16,
                txt_shape=txt_q_shape,
                txt_q_shape=txt_q_shape,
                timestep=ts_bf16,
                update_kv=False,
                use_kv_cache=False,
            ).txt_sample
    
        s = cfg_scale_first_block if step == 0 else args.val_guidance_scale
        drift = s * (drift_cond - drift_uncond) + drift_uncond
        txt = txt - drift * dt

        denoising_step += 1

    for block in dit.blocks:
        block.set_kv_cache(False)

    concatenated_latent = torch.cat([txt_prefix.reshape(batch_size, -1, latent_size), txt.reshape(batch_size, dit.block_size, latent_size)], dim=1)
    
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.no_grad():
        if isinstance(vae, ColaTextVAEModel):
            txt_shape = torch.as_tensor([e.shape[0] for e in concatenated_latent], dtype=torch.long).unsqueeze(1)
            output_concatenated = vae.decode(concatenated_latent.view(-1, concatenated_latent.shape[-1]), txt_shape=txt_shape, txt_q_shape=txt_shape, update_kv=False)
            output_concatenated = output_concatenated.reshape(concatenated_latent.shape[0], concatenated_latent.shape[1], -1)
        else:
            output_concatenated = vae.decode(concatenated_latent)
        output = output_concatenated[:, -chunk_size:]
    
    pred_ids = sample_with_strategies(
        output,
        generated_ids=None,
        temperature=0.0,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.1,
    )

    return target_tokens, pred_ids


def extended_evaluate_task(dit_ddp, vae, tokenizer, task_name, task_data, threshold=1.0):
    if ddp_world_size > 1:
        dit = dit_ddp.module
    else:
        dit = dit_ddp

    dit.eval()

    tasks = {
        'lambada': 'nwp',
        'climbmix': 'nwp',
        'fineweb': 'nwp',
        'mmlu': 'choice',
        'siqa': 'choice',
        'obqa': 'choice',
        'race': 'choice'
    }

    task_type = tasks.get(task_name, 'unknown')

    task_results = list()
    for batch_start in range(0, len(task_data), args.device_batch_size):
        batch_data = task_data[batch_start : batch_start + args.device_batch_size]
        batch_results = generate_task_repaint_inference(
            dit=dit,
            vae=vae,
            tokenizer=tokenizer,
            prompts=batch_data,
            task_name=task_name,
            device=device,
            T=args.T,
            timestep_num=args.val_timesteps,
            guidance_scale=args.val_guidance_scale
        )
        task_results.extend(batch_results)

    scores = [get_score(e['generate'], e['ground_truth'], task_type, e['choices']) for e in task_results]

    scores = [float(s > threshold) for s in scores]

    mean_score = sum(scores) / len(scores)
    mean_score = torch.tensor([mean_score], device=device)

    dit.train()

    if ddp_world_size > 1:
        dist.all_reduce(mean_score, op=dist.ReduceOp.AVG)

    return mean_score.item()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_checkpoint(step, val_loss):
    if not master_process:
        return
    ckpt_dir = os.path.join(args.output_dir, args.run)
    os.makedirs(ckpt_dir, exist_ok=True)

    dit_path = os.path.join(ckpt_dir, f"dit")
    orig_dit.save_pretrained(dit_path)

    meta = {"step": step, "val_fm_loss": val_loss, "config": vars(args)}
    with open(os.path.join(ckpt_dir, f"meta_{step:06d}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print0(f"Saved checkpoint at step {step} to {dit_path}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
if use_muon:
    print0(f"LR schedule (muon): warmup {args.warmup_steps} steps, warmdown {args.warmdown_ratio}, final {args.final_lr_frac}")
else:
    print0(f"LR schedule (adamw): warmup {args.adamw_warmup_steps} steps, cosine decay")
print0(f"Prompt-block prob: {args.prompt_block_prob}")
print(f"[host: {hostname}, rank{ddp_rank}] Starting training for {num_iterations} iterations...")

smooth_loss = 0.0
smooth_relative_error = 0.0
ema_beta = 0.95
val_loss = float("nan")

train_relative_errors = [list() for _ in range(10)]

for step in range(num_iterations):
    t0 = time.time()
    last_step = step == num_iterations - 1

    # --- Eval ---
    if step == 0 or last_step or (args.eval_every > 0 and step % args.eval_every == 0):
        val_loss, val_relative_error, val_relative_error_bins = evaluate(dit, args.eval_steps)
        val_acc = extended_evaluate_nwp(dit, vae, val_loader, args.eval_steps)

        for task_name, task_loader in additional_val_loaders.items():
            val_accs[task_name] = extended_evaluate_nwp(dit, vae, task_loader, args.eval_steps)

        val_accs = dict()

        for task_name, task_data in additional_val_data.items():
            val_accs[task_name] = extended_evaluate_task(dit, vae, tokenizer, task_name, task_data)

        val_accs_str = ', '.join([f"{acc:.2f} ({name})" for name, acc in val_accs.items()])

        val_relative_error_bins = [f"{e:.2f}" for e in val_relative_error_bins]

        print0(f"Step {step:06d} | Val FM loss: {val_loss:.6f} | Val relative FM error: {val_relative_error:.6f} ({' | '.join(val_relative_error_bins)}) | Val acc: {val_acc:.2f} (default), {val_accs_str}")
        wandb_run.log({"step": step, "val/fm_loss": val_loss, "val/fm_relative_error": val_relative_error, "val/acc": val_acc} | {f"val/{name}": acc for name, acc in val_accs.items()})

    # --- Save ---
    if last_step or (args.save_every > 0 and step > 0 and step % args.save_every == 0):
        save_checkpoint(step, val_loss)

    # --- Training step ---
    train_loss = 0.0
    train_relative_error = 0.0
    for micro_step in range(grad_accum_steps):
        is_last_micro = micro_step == grad_accum_steps - 1
        if use_muon or ddp_world_size == 1:
            ctx = nullcontext()
        else:
            ctx = nullcontext() if is_last_micro else dit.no_sync()
        with ctx:
            inputs, _, _ = next(train_loader)
            batch = prepare_batch(inputs, args.max_padded_tail_len)
            loss, relative_errors, ts = flow_matching_step(dit, batch)
            relative_error = relative_errors.mean()
            train_loss += loss.detach() / grad_accum_steps
            train_relative_error += relative_error.detach() / grad_accum_steps
            (loss / grad_accum_steps).backward()

            for re, t in zip(relative_errors, ts):
                train_relative_errors[int(t * 10)].append(re.item())

    # LR update
    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if use_muon and group.get("kind") == "muon":
            group["momentum"] = get_muon_momentum(step)
            group["weight_decay"] = get_weight_decay_schedule(step)

    grad_norm = torch.nn.utils.get_total_norm((orig_dit if ddp_world_size > 1 else dit).parameters()).item()

    # Gradient clipping
    if args.grad_clip > 0:
        clip_params = (orig_dit if ddp_world_size > 1 else dit).parameters()
        if use_muon and ddp_world_size > 1:
            # Global gradient norm via all-reduce (grads not yet synced by DistMuonAdamW)
            local_norm_sq = sum(
                p.grad.detach().norm() ** 2 for p in clip_params if p.grad is not None
            )
            global_norm_sq = torch.tensor([local_norm_sq], device=device)
            dist.all_reduce(global_norm_sq, op=dist.ReduceOp.AVG)
            global_norm = global_norm_sq.sqrt().item()
            if global_norm > args.grad_clip:
                clip_coef = args.grad_clip / (global_norm + 1e-6)
                for p in orig_dit.parameters():
                    if p.grad is not None:
                        p.grad.mul_(clip_coef)
        else:
            torch.nn.utils.clip_grad_norm_(clip_params, args.grad_clip)

    # Optimizer step
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    dt = time.time() - t0

    # Logging
    smooth_loss = ema_beta * smooth_loss + (1 - ema_beta) * train_loss
    debiased = smooth_loss / (1 - ema_beta ** (step + 1))

    smooth_relative_error = ema_beta * smooth_relative_error + (1 - ema_beta) * train_relative_error
    debiased_relative = smooth_relative_error / (1 - ema_beta ** (step + 1))

    if step % 10 == 0 or last_step:
        train_relative_errors = [sum(e) / len(e) if len(e) > 0 else 0 for e in train_relative_errors]
        train_relative_errors = [f"{e:.2f}" for e in train_relative_errors]

        mem_used_MB = round(torch.cuda.max_memory_allocated() / 1024 / 1024)
        print0(f"step {step:06d} | loss: {debiased:.6f} | grad_norm: {grad_norm:.4f} | relative_error: {debiased_relative:.6f} ({' | '.join(train_relative_errors)}) | lr_mul: {lrm:.4f} | dt: {dt * 1000:.0f}ms | mem usage (MB): {mem_used_MB}")

        train_relative_errors = [list() for _ in range(10)]

    wandb_run.log({
        "step": step,
        "train/loss": debiased,
        "train/raw_loss": train_loss,
        "train/relative_error": debiased_relative,
        "train/raw_relative_error": train_relative_error,
        "train/lr_multiplier": lrm,
        "train/dt": dt,
    })

# Cleanup
if ddp_world_size > 1:
    dist.destroy_process_group()

print0("Training complete.")
