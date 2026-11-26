"""IL (DAgger) then heading-only PPO on the RF-only reward. Protocol v5 default."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adwa_env import ADWANavigationEnv, DIFFICULTY_SPECS, EnvConfig
from rfseek.losses.imitation import ILLossWeights, imitation_loss
from rfseek.losses.ppo import heading_ppo_loss
from rfseek.models.policy import RecurrentActorCritic, gae
from rfseek.spec import STOP_POS_WEIGHT
from rfseek.train.buffer import DaggerBuffer
from rfseek.train.collect import (
    clone_diagnostics, collect_dagger_episodes, expert_success_rate,
    spawn_probe, train_dagger,
)
from rfseek.train.config import STAGES_V3, STAGES_V4, STAGES_V5, Stage, stage_config, stages_for
from rfseek.train.evaluate import EVAL_SPLITS, evaluate_detailed, format_eval_block
from rfseek.train.freeze import set_il_trainable, set_ppo_trainable
from rfseek.train.logger import RunLogger


def fit_critic(policy, env, optimizer, device, rollout: int, gamma: float, lam: float):
    policy.train()
    observation = env.reset(split="train")
    hidden = policy.blank_memory(device)
    episode_start = True
    observations, rewards, values, starts, dones = [], [], [], [], []
    window_hidden = (hidden[0].detach().clone(), hidden[1].detach().clone())
    for _ in range(rollout):
        direction, _, value, hidden, _, _ = policy.act(
            torch.as_tensor(observation, device=device), hidden, episode_start,
            sample_stop=False)
        next_observation, reward, done, _ = env.step(direction)
        observations.append(observation)
        rewards.append(reward)
        values.append(value.cpu())
        starts.append(float(episode_start))
        dones.append(float(done))
        observation, episode_start = next_observation, done
        if done:
            observation = env.reset(split="train")
    obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=device)
    rew = torch.as_tensor(rewards, dtype=torch.float32)
    old_values = torch.stack(values)
    starts_t = torch.as_tensor(starts, device=device)
    dones_t = torch.as_tensor(dones)
    with torch.no_grad():
        bootstrap = (torch.tensor(0.0) if episode_start
                     else policy.value(torch.as_tensor(observation, device=device), hidden, False).cpu())
        advantages = gae(rew, old_values, dones_t, bootstrap, gamma=gamma, lam=lam)
        returns = (advantages + old_values).to(device)
    _, _, _, predicted = policy.forward_sequence(obs, starts_t, initial_hidden=window_hidden)
    value_loss = 0.5 * (predicted - returns).pow(2).mean()
    optimizer.zero_grad()
    value_loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
    optimizer.step()
    return float(value_loss.item())


def ppo_update(policy, optimizer, env, device, rng, buffer, args, bc_coef: float,
               weights: ILLossWeights, observation, hidden, episode_start, remaining: int):
    window_hidden = (hidden[0].detach().clone(), hidden[1].detach().clone())
    observations, thetas, log_probs, rewards, values, starts, dones = (
        [], [], [], [], [], [], [])
    recent_success, recent_collide = [], []
    completed = successes = 0
    n_steps = min(args.rollout, remaining)
    for _ in range(n_steps):
        direction, log_prob, value, hidden, theta, _ = policy.act(
            torch.as_tensor(observation, device=device), hidden, episode_start,
            sample_stop=False)
        next_observation, reward, done, info = env.step(direction)
        observations.append(observation)
        thetas.append(theta.detach().cpu())
        log_probs.append(log_prob.cpu())
        rewards.append(reward)
        values.append(value.cpu())
        starts.append(float(episode_start))
        dones.append(float(done))
        recent_collide.append(int(info["collision"]))
        observation, episode_start = next_observation, done
        if done:
            completed += 1
            successes += int(info["reached"])
            recent_success.append(int(info["reached"]))
            observation = env.reset(split="train")
    obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=device)
    act = torch.stack(thetas).to(device)
    old_lp = torch.stack(log_probs).to(device)
    rew = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    old_values = torch.stack(values).to(device)
    starts_t = torch.as_tensor(starts, device=device)
    dones_t = torch.as_tensor(dones, device=device)
    with torch.no_grad():
        bootstrap = (torch.tensor(0.0) if episode_start
                     else policy.value(torch.as_tensor(observation, device=device), hidden, False).cpu())
        advantages = gae(rew.cpu(), old_values.cpu(), dones_t.cpu(), bootstrap,
                         gamma=args.gamma, lam=args.gae_lambda).to(device)
        returns = advantages + old_values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    last_loss = last_entropy = 0.0
    for _ in range(args.epochs):
        loss, entropy, _, _ = heading_ppo_loss(
            policy, obs, act, old_lp, advantages, returns, starts_t, window_hidden,
            clip=args.clip, value_coef=args.value_coef, entropy_coef=args.entropy_coef)
        if bc_coef > 0.0 and len(buffer) > 0:
            b_obs, b_th, b_go, b_st, b_start = buffer.sample_episodes(rng, max_steps=512)
            bc, _, _, _ = imitation_loss(
                policy,
                torch.as_tensor(b_obs, device=device),
                torch.as_tensor(b_th, device=device),
                torch.as_tensor(b_go, device=device),
                torch.as_tensor(b_st, device=device),
                torch.as_tensor(b_start, device=device),
                weights,
            )
            loss = loss + bc_coef * bc
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        optimizer.step()
        last_loss = float(loss.item())
        last_entropy = float(entropy.item())
    stats = {
        "completed": completed, "successes": successes,
        "recent_success": recent_success, "recent_collide": recent_collide,
        "loss": last_loss, "entropy": last_entropy, "steps": n_steps,
    }
    return observation, hidden, episode_start, stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--rollout", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--dagger-max-steps", type=int, default=800)
    parser.add_argument("--dagger-batch-steps", type=int, default=128)
    parser.add_argument("--dagger-patience", type=int, default=120)
    parser.add_argument("--dagger-min-delta", type=float, default=5e-4)
    parser.add_argument("--stop-dwell", type=int, default=4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.001)
    parser.add_argument("--dagger-lr", type=float, default=1.0e-3)
    parser.add_argument("--ppo-lr", type=float, default=3.0e-5)
    parser.add_argument("--eval-interval", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--checkpoint-interval", type=int, default=20_000)
    parser.add_argument("--memory-size", type=int, default=16)
    parser.add_argument("--critic-warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--log-dir", type=str, default="outputs/v5_protocol")
    parser.add_argument("--ckpt-prefix", type=str, default="adwa_v5")
    parser.add_argument("--init-checkpoint", type=str, default="")
    parser.add_argument("--protocol", choices=("v2", "v3", "v4", "v5"), default="v5")
    parser.add_argument("--use-memory", dest="use_memory", action="store_true", default=True)
    parser.add_argument("--no-memory", dest="use_memory", action="store_false")
    parser.add_argument("--rf-only-reward", dest="rf_only_reward", action="store_true", default=True)
    parser.add_argument("--bfs-reward", dest="rf_only_reward", action="store_false")
    parser.add_argument("--select-episodes", type=int, default=0)
    parser.add_argument("--restore-stage-best", action="store_true", default=True)
    parser.add_argument("--no-restore-stage-best", dest="restore_stage_best", action="store_false")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    stages = stages_for(args.protocol)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.protocol in ("v4", "v5") and not args.rf_only_reward:
        raise SystemExit(f"{args.protocol} forbids geodesic-shaped RL reward (see pddl/source_seeking.pddl I3)")

    base_cfg = EnvConfig(rf_only_reward=bool(args.rf_only_reward))
    env = ADWANavigationEnv(stage_config(base_cfg, stages[0]), args.seed)
    logger = RunLogger(Path(args.log_dir))
    logger.write_protocol(env, args, stages)
    print(f"obs={env.observation_size} memory={'smt:' + str(args.memory_size) if args.use_memory else 'off'} "
          f"rf_only_reward={args.rf_only_reward} device={device}", flush=True)

    policy = RecurrentActorCritic(
        env.observation_size, memory_size=args.memory_size,
        use_memory=args.use_memory).to(device)
    Path("checkpoints").mkdir(exist_ok=True)
    buffer = DaggerBuffer()
    total_steps = completed = 0
    recent_successes: deque[int] = deque(maxlen=50)
    recent_collisions: deque[int] = deque(maxlen=1024)
    best_val_success = -1.0
    stage_best: dict[tuple[str, str], tuple[float, float]] = {}
    next_checkpoint = args.checkpoint_interval
    next_eval = args.eval_interval
    il_weights = ILLossWeights(stop_pos_weight=STOP_POS_WEIGHT)

    if args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model"])
        best_val_success = float(ckpt.get("val_success", -1.0))
        print(f"loaded {args.init_checkpoint} val={best_val_success:.1%}", flush=True)

    def checkpoint_payload(**extra):
        data = {
            "model": policy.state_dict(),
            "observation_size": env.observation_size,
            "env_config": asdict(env.config),
            "train_buildings": env.train_buildings,
            "val_buildings": env.val_buildings,
            "test_buildings": env.test_buildings,
            "holdout_buildings": env.test_buildings,
            "total_steps": total_steps,
            "episodes": completed,
            "memory_size": policy.memory_size,
            "use_memory": policy.use_memory,
            "action_dim": 4,
            "protocol": args.protocol,
        }
        data.update(extra)
        return data

    def maybe_eval(tag: str, force: bool = False):
        nonlocal best_val_success, next_eval
        if not force and total_steps < next_eval:
            return "", 0.0, 0.0
        difficulty = env.config.difficulty
        print(f"eval at steps={total_steps} [{tag}] difficulty={difficulty} "
              f"({args.eval_episodes} ep × train/val/test, greedy)...", flush=True)
        eval_env = ADWANavigationEnv(env.config, seed=args.seed + total_steps)
        select_n = args.select_episodes or args.eval_episodes
        by_split = {
            split: evaluate_detailed(policy, eval_env, device,
                                     select_n if split == "val" else args.eval_episodes, split)
            for split in EVAL_SPLITS
        }
        logger.log_eval(steps=total_steps, phase=tag, difficulty=difficulty, by_split=by_split)
        print(format_eval_block(by_split, difficulty), flush=True)
        train_s = by_split["train"]["success"]
        val_s = by_split["val"]["success"]
        test_s = by_split["test"]["success"]
        text = (f" train-eval={train_s:.1%} ({by_split['train']['return']:6.2f})"
                f" val-eval={val_s:.1%} ({by_split['val']['return']:6.2f})"
                f" test-eval={test_s:.1%} ({by_split['test']['return']:6.2f})")
        if val_s > best_val_success:
            best_val_success = val_s
            torch.save(checkpoint_payload(
                val_success=val_s, test_success=test_s, train_success=train_s, phase=tag,
                difficulty=difficulty), f"checkpoints/{args.ckpt_prefix}_best.pt")
        kind = "dagger" if tag.startswith("dagger") else "ft"
        score = (val_s, by_split["val"]["spl"])
        key = (kind, difficulty)
        if key not in stage_best or score > stage_best[key]:
            stage_best[key] = score
            path = Path("checkpoints") / f"{args.ckpt_prefix}_{kind}best_{difficulty}.pt"
            torch.save(checkpoint_payload(
                val_success=val_s, val_spl=by_split["val"]["spl"], test_success=test_s,
                train_success=train_s, phase=tag, difficulty=difficulty), path)
            logger.event("stage_best", ckpt_kind=kind, difficulty=difficulty,
                         steps=total_steps, val_success=val_s, path=str(path))
        next_eval = total_steps + args.eval_interval
        return text, train_s, val_s

    def maybe_snapshot():
        nonlocal next_checkpoint
        if total_steps < next_checkpoint:
            return
        snap = Path("checkpoints") / f"{args.ckpt_prefix}_step{total_steps:07d}.pt"
        torch.save(checkpoint_payload(), snap)
        print(f"saved {snap}", flush=True)
        next_checkpoint += args.checkpoint_interval

    def log_line(phase: str, extra: str = ""):
        print(f"steps={total_steps:>7} episodes={completed:>4} phase={phase} "
              f"recent-success={sum(recent_successes)}/{len(recent_successes)} "
              f"{extra} kappa={float(policy.concentration().detach()):.2f}", flush=True)

    def restore_best(stage: Stage):
        if not args.restore_stage_best:
            return
        candidates = [k for k in (("ft", stage.difficulty), ("dagger", stage.difficulty))
                      if k in stage_best]
        if not candidates:
            return
        kind, diff = max(candidates, key=lambda k: stage_best[k])
        path = Path("checkpoints") / f"{args.ckpt_prefix}_{kind}best_{diff}.pt"
        policy.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
        print(f"stage={stage.name} restored {path} val={stage_best[(kind, diff)][0]:.1%}", flush=True)

    for stage in stages:
        if total_steps >= args.timesteps:
            break
        cfg = stage_config(base_cfg, stage)
        env.apply_curriculum(cfg)
        spec = DIFFICULTY_SPECS[stage.difficulty]
        print(f"=== stage={stage.name} geo {spec['min_m']:.1f}–{spec['max_m']:.1f} m ===", flush=True)
        logger.event("stage_start", stage=stage.name, difficulty=stage.difficulty, steps=total_steps)
        for split in EVAL_SPLITS:
            probe_text, probe_stats = spawn_probe(env, n=8, split=split)
            print(f"stage={stage.name} spawn probe {probe_text}", flush=True)
            logger.event("spawn_probe", stage=stage.name, **probe_stats)
        expert_s = expert_success_rate(env, episodes=max(4, args.eval_episodes // 2))
        print(f"stage={stage.name} expert-only train success={expert_s:.1%}", flush=True)

        set_il_trainable(policy)
        optimizer = torch.optim.Adam(policy.parameters(), lr=args.dagger_lr)
        for agg in range(stage.aggregations):
            if total_steps >= args.timesteps:
                break
            beta = 1.0 if stage.aggregations == 1 else 1.0 - agg / (stage.aggregations - 1)
            mix_success, n_steps, reached = collect_dagger_episodes(
                policy, env, device, rng, beta, stage.collect_episodes, buffer,
                stop_dwell=args.stop_dwell)
            total_steps += n_steps
            completed += stage.collect_episodes
            recent_successes.extend(reached)
            fit = train_dagger(
                policy, optimizer, buffer, rng, device, args.dagger_max_steps, il_weights,
                batch_steps=args.dagger_batch_steps, patience=args.dagger_patience,
                min_delta=args.dagger_min_delta)
            clone = clone_diagnostics(policy, env, device, episodes=args.eval_episodes)
            eval_text, train_s, _ = maybe_eval(f"dagger-{stage.name}-{agg}", force=True)
            log_line(f"dagger/{stage.name}/agg{agg} beta={beta:.2f}",
                     extra=(f"{eval_text} dagger[loss={fit['loss']:.3f} h={fit['heading_nll']:.3f}"
                            f" go={fit['go_bce']:.3f} s={fit['stop_bce']:.3f} steps={fit['steps']}]"
                            f" clone[head_err={clone['head_err_deg']:.0f}deg"
                            f" go_acc={clone['go_acc']:.0%}"
                            f" stop_recall={clone['stop_recall']:.0%}"
                            f" stop_fp={clone['stop_fp']:.0%}] expert-mix={mix_success:.1%}"))
            maybe_snapshot()
            logger.event(
                "dagger_agg", stage=stage.name, agg=agg, beta=beta, steps=total_steps,
                mix_success=mix_success, dagger_loss=fit["loss"],
                heading_nll=fit["heading_nll"], go_bce=fit["go_bce"],
                stop_bce=fit["stop_bce"], head_err_deg=clone["head_err_deg"],
                go_acc=clone["go_acc"], stop_recall=clone["stop_recall"],
            )
        dagger_ckpt = Path("checkpoints") / f"{args.ckpt_prefix}_dagger_{stage.name}.pt"
        torch.save(checkpoint_payload(phase=f"dagger-{stage.name}"), dagger_ckpt)
        print(f"saved DAgger-only {dagger_ckpt}", flush=True)

        ppo_budget = min(stage.ppo_steps, max(0, args.timesteps - total_steps))
        if ppo_budget <= 0:
            maybe_eval(f"end-{stage.name}", force=True)
            torch.save(checkpoint_payload(phase=f"end-{stage.name}"),
                       Path("checkpoints") / f"{args.ckpt_prefix}_{stage.name}.pt")
            restore_best(stage)
            continue

        set_ppo_trainable(policy, True)
        optimizer = torch.optim.Adam(
            [p for p in policy.parameters() if p.requires_grad], lr=args.ppo_lr)
        for _ in range(args.critic_warmup):
            if total_steps >= args.timesteps:
                break
            vloss = fit_critic(policy, env, optimizer, device, args.rollout, args.gamma, args.gae_lambda)
            total_steps += args.rollout
            log_line(f"critic/{stage.name}", extra=f" value-loss={vloss:.3f}")

        observation = env.reset(split="train")
        hidden = policy.blank_memory(device)
        episode_start = True
        ppo_done = 0
        while ppo_done < ppo_budget and total_steps < args.timesteps:
            observation, hidden, episode_start, stats = ppo_update(
                policy, optimizer, env, device, rng, buffer, args, stage.bc_coef,
                il_weights, observation, hidden, episode_start,
                remaining=min(args.rollout, ppo_budget - ppo_done, args.timesteps - total_steps),
            )
            total_steps += stats["steps"]
            ppo_done += stats["steps"]
            completed += stats["completed"]
            recent_successes.extend(stats["recent_success"])
            recent_collisions.extend(stats["recent_collide"])
            eval_text, _, _ = maybe_eval(f"ppo-{stage.name}")
            log_line(f"ppo/{stage.name}", extra=(
                f"{eval_text} loss={stats['loss']:.3f} entropy={stats['entropy']:.3f}"))
            maybe_snapshot()

        maybe_eval(f"end-{stage.name}", force=True)
        torch.save(checkpoint_payload(phase=f"end-{stage.name}"),
                   Path("checkpoints") / f"{args.ckpt_prefix}_{stage.name}.pt")
        restore_best(stage)

    final = Path("checkpoints") / f"{args.ckpt_prefix}_step{total_steps:07d}.pt"
    torch.save(checkpoint_payload(phase="final"), final)
    print(f"saved {final}  best val={max(best_val_success, 0.0):.1%}", flush=True)
    logger.event("final", steps=total_steps, best_val_success=max(best_val_success, 0.0))
    logger.close()


if __name__ == "__main__":
    main()
