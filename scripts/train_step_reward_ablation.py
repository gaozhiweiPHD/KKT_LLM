"""Matched-budget three-arm post-training experiment; legacy trainer is unchanged."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
import yaml
from kkt_agent.llm import load_model, set_seed, trainable_snapshot, parameter_audit
from kkt_agent.grpo import group_rollout, grpo_update
from kkt_agent.step_rewards import step_rewards, matched_advantages
from kkt_agent.io import load_qps, read_jsonl, dump_json
from train_grpo import save_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["baseline", "credit", "process"], required=True)
    p.add_argument("--config", default="configs/grpo.yaml")
    p.add_argument("--sft", default="checkpoints/sft/final")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--process-weight", type=float, default=.1)
    p.add_argument("--curriculum-level", type=int, choices=[0, 1, 2])
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg.update(arm=a.arm, seed=a.seed, max_steps=a.steps,
               process_weight=a.process_weight if a.arm=="process" else 0.,
               start_adapter=str(Path(a.sft).resolve()), discount=1.,
               credit_estimator="same-state Monte Carlo group normalization",
               fixed_curriculum_level=a.curriculum_level, validation_selection=False)
    dump_json(out/"config.json", cfg)
    source_paths = [Path(__file__), Path("kkt_agent/grpo.py"), Path("kkt_agent/step_rewards.py"),
                    Path(a.sft)/"adapter_model.safetensors", Path("data/train.jsonl"),
                    Path("data/curriculum.jsonl"), Path(a.config)]
    dump_json(out/"provenance.json",
              {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model, tok = load_model(cfg["model"], a.sft, trainable=True)
    model.enable_input_require_grads()
    before = trainable_snapshot(model)
    assert all("lora_" in n for n in before)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg["learning_rate"], weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.)
    corpus = {q.problem_id:q for q in load_qps("data/train.jsonl")}
    tasks = list(read_jsonl("data/curriculum.jsonl"))
    levels = {i:[t for t in tasks if t["level"]==i] for i in range(3)}
    start = time.perf_counter()
    varied = nonzero = 0
    with (out/"training.jsonl").open("w") as log, (out/"rollouts.jsonl").open("w") as traces:
        for step in range(a.steps):
            level = a.curriculum_level if a.curriculum_level is not None else (0 if step<40 else 1 if step<100 else 2)
            horizon = [4,12,20][level]
            task = levels[level][int(rng.integers(len(levels[level])))]
            q = corpus[task["problem_id"]]
            model.gradient_checkpointing_disable()
            envs, trajectories, base_rewards = group_rollout(
                model, tok, q, task["initial_active"], cfg["num_generations"],
                horizon, cfg["temperature"], cfg["max_new_tokens"], "B")
            decomposed = [step_rewards(e, cfg["process_weight"]) for e in envs]
            rs = [r for r, _ in decomposed]
            areas = [area for _, area in decomposed]
            totals = np.array([r.sum() for r in rs])
            np.testing.assert_allclose(totals, base_rewards-cfg["process_weight"]*np.asarray(areas), atol=1e-12)
            if a.arm=="baseline": totals=base_rewards.copy()
            step_adv, rtg, coverage = matched_advantages(trajectories, rs)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            update = grpo_update(model, optimizer, scaler, trajectories, totals,
                                 cfg["temperature"], cfg["clip_epsilon"],
                                 turn_advantages=None if a.arm=="baseline" else step_adv)
            varied += int(totals.std()>1e-8)
            nonzero += int(update["grad_norm"]>0)
            row = {"step":step+1, "arm":a.arm, "problem_id":q.problem_id,
                   "initial_active":task["initial_active"], "level":level, "horizon":horizon,
                   "rewards":totals.tolist(), "base_rewards":base_rewards.tolist(),
                   "residual_areas":areas, "group_success_rate":float(np.mean([e.success for e in envs])),
                   "mean_actions":float(np.mean([e.steps for e in envs])),
                   "input_tokens":sum(e.input_tokens for e in envs),
                   "output_tokens":sum(e.output_tokens for e in envs),
                   "seconds":time.perf_counter()-start, **coverage, **update}
            log.write(json.dumps(row)+"\n")
            log.flush()
            print(json.dumps({k:row[k] for k in ["arm","step","level","group_success_rate","mean_actions",
                  "grad_norm","later_matched_coverage","nonzero_later_turns","seconds"]}), flush=True)
            for i,e in enumerate(envs):
                traces.write(json.dumps({"step":step+1, "group_member":i, "record":e.record(),
                    "history":e.history, "step_rewards":rs[i].tolist(), "returns_to_go":rtg[i],
                    "advantages":update["turn_advantages"][i],
                    "token_turns":[{"state_key":t.state_key, "prompt_ids":t.prompt_ids,
                      "completion_ids":t.completion_ids, "old_replay_logprobs":t.old_logprobs.tolist(),
                      "sampling_logprobs":t.sampling_logprobs} for t in trajectories[i]]})+"\n")
            traces.flush()
            if (step+1)%100==0:
                save_checkpoint(model,tok,optimizer,scaler,rng,step+1,out/f"checkpoint-{step+1}",cfg)
    save_checkpoint(model,tok,optimizer,scaler,rng,a.steps,out/"final",cfg)
    audit = parameter_audit(model,before)
    audit.update(steps=a.steps, groups_with_reward_variance=varied, updates_with_nonzero_gradient=nonzero,
                 seconds=time.perf_counter()-start, config=cfg,
                 gpu=torch.cuda.get_device_name(0), peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
    dump_json(out/"parameter_audit.json",audit)
    if nonzero and audit["changed_parameters"]==0: raise AssertionError("No LoRA update")
    print(json.dumps(audit),flush=True)


if __name__=="__main__":
    main()
