import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from kkt_agent.grpo import group_rollout, grpo_update
from kkt_agent.io import dump_json, load_qps, read_jsonl
from kkt_agent.llm import load_model, parameter_audit, set_seed, trainable_snapshot
from kkt_agent.step_rewards import score_group


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train GRPO, Credit or Process from an SFT adapter."
    )
    parser.add_argument("--arm", choices=["baseline", "credit", "process"], required=True)
    parser.add_argument("--config", default="configs/grpo.yaml")
    parser.add_argument("--sft", default="checkpoints/sft/final")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--process-weight", type=float, default=0.1)
    parser.add_argument("--curriculum-level", type=int, choices=[0, 1, 2])
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def save_run_config(args, out):
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.update(
        arm=args.arm,
        seed=args.seed,
        max_steps=args.steps,
        process_weight=args.process_weight if args.arm == "process" else 0.0,
        start_adapter=str(Path(args.sft).resolve()),
        discount=1.0,
        credit_estimator="trajectory"
        if args.arm == "baseline"
        else "same-state Monte Carlo group normalization",
        fixed_curriculum_level=args.curriculum_level,
        validation_selection=False,
    )
    dump_json(out / "config.json", cfg)
    source_paths = [
        Path(__file__),
        Path("kkt_agent/grpo.py"),
        Path("kkt_agent/step_rewards.py"),
        Path(args.sft) / "adapter_model.safetensors",
        Path("data/train.jsonl"),
        Path("data/curriculum.jsonl"),
        Path(args.config),
    ]
    dump_json(
        out / "provenance.json",
        {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
    )
    return cfg


def curriculum(tasks, rng, steps, fixed_level=None):
    levels = [[task for task in tasks if task["level"] == level] for level in range(3)]
    for step in range(1, steps + 1):
        level = fixed_level
        if level is None:
            level = 0 if step <= 40 else 1 if step <= 100 else 2
        choices = levels[level]
        task = choices[int(rng.integers(len(choices)))]
        yield step, task, (4, 12, 20)[level]


def write_traces(stream, step, envs, trajectories, rewards, returns, advantages):
    for i, env in enumerate(envs):
        turns = [
            {
                "state_key": turn.state_key,
                "prompt_ids": turn.prompt_ids,
                "completion_ids": turn.completion_ids,
                "old_replay_logprobs": turn.old_logprobs.tolist(),
                "sampling_logprobs": turn.sampling_logprobs,
            }
            for turn in trajectories[i]
        ]
        trace = {
            "step": step,
            "group_member": i,
            "record": env.record(),
            "history": env.history,
            "step_rewards": rewards[i].tolist(),
            "returns_to_go": returns[i],
            "advantages": advantages[i],
            "token_turns": turns,
        }
        print(json.dumps(trace), file=stream)
    stream.flush()


def main():
    from train_grpo import save_checkpoint

    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = save_run_config(args, out)
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, tok = load_model(cfg["model"], args.sft, trainable=True)
    model.enable_input_require_grads()
    before = trainable_snapshot(model)
    assert all("lora_" in n for n in before)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["learning_rate"],
        weight_decay=0.0,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    corpus = {q.problem_id: q for q in load_qps("data/train.jsonl")}
    tasks = list(read_jsonl("data/curriculum.jsonl"))
    schedule = curriculum(tasks, rng, args.steps, args.curriculum_level)
    start = time.perf_counter()
    varied = nonzero = 0
    with (out / "training.jsonl").open("w") as log, (out / "rollouts.jsonl").open("w") as traces:
        for step, task, horizon in schedule:
            problem = corpus[task["problem_id"]]
            model.gradient_checkpointing_disable()
            envs, trajectories, base_rewards = group_rollout(
                model,
                tok,
                problem,
                task["initial_active"],
                cfg["num_generations"],
                horizon,
                cfg["temperature"],
                cfg["max_new_tokens"],
                "B",
            )
            totals, advantages, rewards, returns, areas, coverage = score_group(
                envs, trajectories, base_rewards, cfg
            )
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            update = grpo_update(
                model,
                optimizer,
                scaler,
                trajectories,
                totals,
                cfg["temperature"],
                cfg["clip_epsilon"],
                turn_advantages=advantages,
            )
            varied += int(totals.std() > 1e-8)
            nonzero += int(update["grad_norm"] > 0)
            row = {
                "step": step,
                "arm": args.arm,
                "problem_id": problem.problem_id,
                "initial_active": task["initial_active"],
                "level": task["level"],
                "horizon": horizon,
                "rewards": totals.tolist(),
                "base_rewards": base_rewards.tolist(),
                "residual_areas": areas,
                "group_success_rate": float(np.mean([e.success for e in envs])),
                "mean_actions": float(np.mean([e.steps for e in envs])),
                "input_tokens": sum(e.input_tokens for e in envs),
                "output_tokens": sum(e.output_tokens for e in envs),
                "seconds": time.perf_counter() - start,
                **coverage,
                **update,
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in [
                            "arm",
                            "step",
                            "level",
                            "group_success_rate",
                            "mean_actions",
                            "grad_norm",
                            "later_matched_coverage",
                            "nonzero_later_turns",
                            "seconds",
                        ]
                    }
                ),
                flush=True,
            )
            write_traces(
                traces, step, envs, trajectories, rewards, returns, update["turn_advantages"]
            )
            if step % 100 == 0:
                save_checkpoint(
                    model, tok, optimizer, scaler, rng, step, out / f"checkpoint-{step}", cfg
                )
    save_checkpoint(model, tok, optimizer, scaler, rng, args.steps, out / "final", cfg)
    audit = parameter_audit(model, before)
    audit.update(
        steps=args.steps,
        groups_with_reward_variance=varied,
        updates_with_nonzero_gradient=nonzero,
        seconds=time.perf_counter() - start,
        config=cfg,
        gpu=torch.cuda.get_device_name(0),
        peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
    )
    dump_json(out / "parameter_audit.json", audit)
    if nonzero and audit["changed_parameters"] == 0:
        raise AssertionError("No LoRA update")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
