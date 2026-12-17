"""Modality-agnostic pretraining loop.

Drives any :class:`acuity.modality.Modality` through the shared recipe: meta-build
→ init → compile, hybrid Muon+AdamW optimizer, three-stage schedule, gradient
accumulation with prefetch (next batch fetched while the backward is in
flight), debiased-EMA train loss, MFU% / tok/s / ETA, periodic eval + checkpoint,
wandb gated by ``--run=dummy``.

Derived from nanochat's training loop; the modality abstracts away the data /
loss / eval specifics so text and RNA share this one loop.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import time
from dataclasses import asdict

import torch

from .optimizer import create_optimizer
from .runtime import DummyWandb
from .schedule import Schedule, decoupled_s_mult


def train(modality, args, hw) -> None:
    device = hw.device
    synchronize = torch.cuda.synchronize if hw.device_type == "cuda" else (lambda: None)
    get_max_memory = torch.cuda.max_memory_allocated if hw.device_type == "cuda" else (lambda: 0)
    if hw.device_type == "cuda":
        hw.print0(f"GPU: {hw.gpu_name} | Peak FLOPS (bf16): {hw.peak_flops:.2e}")

    # --- configs ---
    model_config, opt_config, budget = modality.build_configs(args, hw)
    run_name = args.run
    model_tag = args.model_tag if args.model_tag is not None else run_name

    # --- model: meta-build → to_empty → seeded init → bf16 → compile ---
    with torch.device("meta"):
        model = modality.build_model(model_config)
    model.to_empty(device=device)
    torch.manual_seed(args.seed)
    model.init_weights()
    # Parameters in bf16 (the recipe). --param-dtype fp32 keeps fp32 master
    # weights and runs the forward and eval under bf16 autocast: in bf16 a small
    # update rounds away (late in the warmdown most Muon updates do), in fp32 it lands.
    param_dtype = getattr(args, "param_dtype", "bf16")
    if param_dtype == "bf16":
        model.to(torch.bfloat16)
        amp = contextlib.nullcontext
    else:
        amp = lambda: torch.autocast(device_type=hw.device_type, dtype=torch.bfloat16)
        hw.print0("[trainer] fp32 master weights; forward and eval under bf16 autocast")
    # The decoupled learnable scale lives in fp32: a bf16 scalar cannot take a
    # 0.01 step in ln s (its spacing near ln 16 is 0.0156). --s-theta-fp32 does
    # the same for the scale on the main-optimizer route, whose bf16 θ otherwise
    # cannot move at the default rate.
    if getattr(args, "s_optim", "group") == "decoupled" or getattr(args, "s_theta_fp32", False):
        sp = getattr(model, "scale_param", None)
        assert sp is not None, "--s-optim decoupled / --s-theta-fp32 need --learnable-scale"
        sp.theta.data = sp.theta.data.float()
        hw.print0(f"[trainer] learnable scale θ held in fp32 ({sp.param} coordinate)")
    # The q/k gains live in fp32 for the same reason: near 1 the bf16 spacing is
    # 0.0078, wider than an AdamW step at the gains' rate, so a bf16 gain never moves.
    for name, prm in model.named_parameters():
        if name.endswith("qk_gain"):
            prm.data = prm.data.float()
            hw.print0(f"[trainer] {name} held in fp32 {tuple(prm.shape)}")
    torch._dynamo.config.cache_size_limit = 64
    # Whole-model compile (dynamic shapes keep the cache from thrashing across
    # train and eval). ACUITY_COMPILE=0 → run eager; ACUITY_COMPILE_DYNAMIC=0 →
    # static-shape compile.
    if os.environ.get("ACUITY_COMPILE", "1") != "0":
        dynamic = os.environ.get("ACUITY_COMPILE_DYNAMIC", "1") != "0"
        model = torch.compile(model, dynamic=dynamic)
    else:
        hw.print0("[trainer] torch.compile disabled (ACUITY_COMPILE=0), eager mode")
    hw.print0(f"[{modality.name}] model config:\n{json.dumps(asdict(model_config), indent=2)}")

    # --- optimizer ---
    optimizer = create_optimizer(model, opt_config, distributed=hw.ddp)
    hw.print0(f"[trainer] rates: embedding {opt_config.embedding_lr:.4g} | head {opt_config.unembedding_lr:.4g} | "
              f"matrix {opt_config.matrix_lr:.4g} (lr_scale {opt_config.lr_scale:.4g} × lr_mult {opt_config.lr_mult:g}); "
              f"AdamW decay: embedding {opt_config.embedding_weight_decay:.3g} | head {opt_config.unembedding_weight_decay:.3g} "
              f"(× {opt_config.adamw_decay_mult:g} nominal); params {param_dtype}")
    # The decoupled learnable-s optimizer: its own Adam on the scale's θ, not
    # multiplied by the trunk's warmup/decay; hold → decay → frozen.
    scale_param = getattr(model, "scale_param", None)
    s_optimizer = None
    if getattr(args, "s_optim", "group") == "decoupled":
        assert opt_config.softmax_scale_decoupled, "the modality must route the scale out of the main optimizer"
        assert not any(p is scale_param.theta for g in optimizer.param_groups for p in g["params"]), \
            "scale θ must not be in the main optimizer under --s-optim decoupled"
        s_optimizer = torch.optim.Adam([scale_param.theta], lr=args.s_lr, betas=(0.9, 0.95),
                                       eps=1e-10, weight_decay=0.0)
        hw.print0(f"[trainer] decoupled s optimizer: Adam lr {args.s_lr} on {scale_param.param}(θ), "
                  f"hold {args.s_front_frac:.2f} → decay {args.s_decay_frac:.2f} → frozen; init s = {scale_param.init_value:g}")

    # --- wandb ---
    user_config = {
        "modality": modality.name,
        "model": asdict(model_config),
        "budget": asdict(budget),
        "optimizer": asdict(opt_config),
    }
    use_dummy = run_name == "dummy" or not hw.is_master
    if use_dummy:
        wandb_run = DummyWandb()
    else:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, name=run_name, config=user_config)

    # --- data ---
    train_loader, make_val_loader = modality.build_dataloaders(model_config, budget, hw)
    x, y, state = next(train_loader)

    # --- schedule + bookkeeping ---
    num_steps = budget.target_steps
    sched = Schedule(opt_config, num_steps,
                     s_lr_peak=args.s_lr_peak,
                     s_lr_frontload_frac=args.s_lr_frontload_frac,
                     s_lr_hold_steps=args.s_lr_hold_steps)
    num_iters_per_step = budget.num_iters_per_step
    tokens_per_step = modality.tokens_per_step(budget)
    flops_per_token = model.estimate_flops() if hasattr(model, "estimate_flops") else 0.0
    metric_name, metric_dir = modality.primary_metric
    best_metric = float("inf") if metric_dir == "min" else float("-inf")

    step = 0
    smooth_train_loss = 0.0
    total_training_time = 0.0
    first_iter = True
    hw.print0(f"Training {num_steps} steps × {num_iters_per_step} micro-batches/step")

    while True:
        last_step = step == num_steps
        flops_so_far = flops_per_token * tokens_per_step * step

        # periodic eval
        if last_step or (args.eval_every > 0 and step > 0 and step % args.eval_every == 0):
            model.eval()
            with amp():
                metrics = modality.evaluate(model, hw, make_val_loader, args.eval_steps)
            model.train()
            if metric_name in metrics:
                best_metric = (min if metric_dir == "min" else max)(best_metric, metrics[metric_name])
            hw.print0(f"step {step:05d} | " + " | ".join(f"{k}: {v:.6f}" for k, v in metrics.items()))
            wandb_run.log({"step": step, "total_training_flops": flops_so_far,
                           **{f"val/{k}": v for k, v in metrics.items()}})

        # periodic checkpoint
        if last_step or (args.save_every > 0 and step > 0 and step % args.save_every == 0):
            ckpt_meta = {
                "step": step,
                "user_config": user_config,
                "dataloader_state_dict": state,
                "loop_state": {"smooth_train_loss": smooth_train_loss,
                               "total_training_time": total_training_time},
            }
            # rank 0 writes the weights and the meta; every rank writes its own
            # optimizer state (the distributed optimizer shards it across ranks)
            optim_state = {"optimizer": optimizer.state_dict(),
                           "scale_optimizer": s_optimizer.state_dict() if s_optimizer is not None else None}
            model.save(model_tag, step, optim_state, ckpt_meta, rank=hw.rank)
            if hw.ddp:
                torch.distributed.barrier()                # the checkpoint is complete before anyone moves on

        if last_step:
            break

        # --- one optimizer step: grad accumulation + prefetch ---
        synchronize()
        t0 = time.time()
        for _ in range(num_iters_per_step):
            with amp():
                logits = model(x)
                loss = modality.loss(logits, y)
            train_loss = loss.detach()
            (loss / num_iters_per_step).backward()
            x, y, state = next(train_loader)   # prefetch during backward

        lrm = sched.apply(optimizer, step)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if s_optimizer is not None:
            s_mult = decoupled_s_mult(step, num_steps, args.s_front_frac, args.s_decay_frac)
            if s_mult > 0.0 and scale_param.theta.grad is not None:
                if hw.ddp:
                    torch.distributed.all_reduce(scale_param.theta.grad, op=torch.distributed.ReduceOp.AVG)
                for g in s_optimizer.param_groups:
                    g["lr"] = args.s_lr * s_mult
                s_optimizer.step()
            s_optimizer.zero_grad(set_to_none=True)

        train_loss_f = train_loss.item()
        synchronize()
        dt = time.time() - t0

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased = smooth_train_loss / (1 - ema_beta ** (step + 1))
        if step > 10:
            total_training_time += dt
        tok_per_sec = int(tokens_per_step / dt) if dt > 0 else 0
        mfu = 0.0
        if flops_per_token and hw.peak_flops != float("inf") and dt > 0:
            mfu = 100 * (flops_per_token * tokens_per_step / dt) / (hw.peak_flops * hw.world_size)
        steps_done = step - 10
        eta_str = ""
        if steps_done > 0:
            eta_s = (num_steps - step) * (total_training_time / steps_done)
            eta_str = f" | eta: {eta_s / 60:.1f}m"
        s_str = ""
        if scale_param is not None:                      # the learnable scale's trajectory, every step
            s_str = f" | s: {scale_param.value().detach().float().mean().item():.4f}"
        hw.print0(
            f"step {step:05d}/{num_steps:05d} ({100*step/num_steps:.2f}%) | "
            f"loss: {debiased:.6f} | lrm: {lrm:.2f} | dt: {dt*1000:.2f}ms | "
            f"tok/sec: {tok_per_sec:,} | mfu: {mfu:.2f}% | time: {total_training_time/60:.2f}m{eta_str}{s_str}"
        )
        if step % 100 == 0:
            wandb_run.log({"step": step, "total_training_flops": flops_so_far,
                           "total_training_time": total_training_time,
                           "train/loss": debiased, "train/lrm": lrm,
                           "train/tok_per_sec": tok_per_sec, "train/mfu": mfu})

        step += 1
        if first_iter:
            gc.collect(); gc.freeze(); gc.disable()
            first_iter = False
        elif step % 5000 == 0:
            gc.collect()

    hw.print0(f"Peak memory: {get_max_memory() / 1024 / 1024:.2f} MiB")
    hw.print0(f"Total training time: {total_training_time/60:.2f} m")
    hw.print0(f"Best {metric_name}: {best_metric:.6f}")
    wandb_run.finish()
    hw.cleanup()
