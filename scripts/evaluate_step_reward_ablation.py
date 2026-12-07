"""One common cold-start test subset, final certificates, all three arms plus SFT."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from kkt_agent.io import load_qps, read_jsonl, dump_json
from kkt_agent.llm import QwenPolicy
from kkt_agent.batch_eval import evaluate_batches
from kkt_agent.active_set_env import ActiveSetEnv
from kkt_agent.baselines import greedy
from kkt_agent.kkt_verifier import verify
from kkt_agent.step_rewards import padded_costs

def prepare(out, count):
    path=out/"selection.json"
    if path.exists():
        selection=json.loads(path.read_text())
        assert all(len(selection[s])==count for s in ("test_id","test_ood"))
        return selection
    rng=np.random.default_rng(20261117)
    selection={}
    ids=[q.problem_id for q in load_qps("data/test_id.jsonl")]
    selection["test_id"]=sorted(rng.choice(ids,count,replace=False).tolist())
    strata=defaultdict(list)
    for row in read_jsonl("data/test_ood.metadata.jsonl"):
        strata[row["n"]].append(row["problem_id"])
    assert len(strata)==2 and count%2==0
    selection["test_ood"]=sorted(x for key in sorted(strata)
        for x in rng.choice(strata[key],count//2,replace=False).tolist())
    selection["sampling_seed"]=20261117
    selection["ood_strata"]={str(k):len(v) for k,v in strata.items()}
    selection["source_hashes"]={s:hashlib.sha256(Path(f"data/{s}.jsonl").read_bytes()).hexdigest()
                               for s in ["test_id","test_ood"]}
    dump_json(path,selection)
    return selection

def finish_record(rec,history,q):
    candidate=history[-1]["candidate"]
    cert=verify(q,np.asarray(candidate["x"]),np.asarray(candidate["lambda"]),1e-5)
    assert cert.success==rec["kkt_candidate"]
    assert rec["success"]==(cert.success and rec["reason"]=="kkt_success")
    for key in ["stationarity","primal","dual","complementarity"]:
        np.testing.assert_allclose(getattr(cert,key),rec[key],rtol=1e-9,atol=1e-12)
    rec["certificate_rechecked"]=True
    rec["residual_area"]=float(np.mean(padded_costs(history,20)))
    rec["max_residual"]=max(rec[k] for k in ["stationarity","primal","dual","complementarity"])
    rec["first_verified_step"]=next((i for i,s in enumerate(history) if s["residuals"]["success"]),21)
    return rec

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="results/step_reward_20261117")
    p.add_argument("--count",type=int,default=128)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--seeds",nargs="+",type=int,default=[11,22])
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--methods",nargs="+",default=["sft","baseline","credit","process","greedy"])
    a=p.parse_args()
    root=Path(a.root); out=root/"evaluation"; out.mkdir(parents=True,exist_ok=True)
    selection=prepare(out,a.count)
    if a.prepare_only:
        print(json.dumps(selection),flush=True); return
    qps={s:[q for q in load_qps(f"data/{s}.jsonl") if q.problem_id in set(selection[s])]
         for s in ["test_id","test_ood"]}
    for method in a.methods:
        target=out/f"{method}.jsonl"
        if target.exists(): raise FileExistsError(target)
        start=time.perf_counter()
        policy=None if method=="greedy" else QwenPolicy(adapter=
            "checkpoints/sft/final" if method=="sft" else str(root/method/"final"))
        with target.open("w") as rows,(out/f"{method}_traces.jsonl").open("w") as traces:
            for split,problems in qps.items():
                lookup={q.problem_id:q for q in problems}
                for seed in ([0] if method=="greedy" else a.seeds):
                    if policy is not None:
                        policy.seed(seed)
                        results=evaluate_batches(policy,problems,a.batch_size)
                    else:
                        def greedy_results():
                            for q in problems:
                                e=ActiveSetEnv(q)
                                while not e.done: e.step(greedy(e))
                                e.history[-1]["candidate"]={"x":e.solution.x.tolist(),"lambda":e.solution.lam.tolist()}
                                yield e.record(),e.history
                        results=greedy_results()
                    successes=0
                    for i,(rec,history) in enumerate(results):
                        rec=finish_record(rec,history,lookup[rec["problem_id"]])
                        rec.update(method=method,split=split,seed=seed)
                        successes+=rec["success"]
                        rows.write(json.dumps(rec)+"\n"); rows.flush()
                        traces.write(json.dumps({"method":method,"split":split,"seed":seed,
                            "problem_id":rec["problem_id"],"history":history})+"\n")
                        if (i+1)%32==0:
                            print(json.dumps({"evaluation":method,"split":split,"seed":seed,
                                  "completed":i+1,"successes":successes,"seconds":time.perf_counter()-start}),flush=True)
                    traces.flush()
        dump_json(out/f"{method}_runtime.json",{"seconds":time.perf_counter()-start,
            "inference_seeds":a.seeds if policy is not None else [0],"count_per_split":a.count,
            "batch_size":a.batch_size if policy is not None else 1,"certificate_recheck":True})
        del policy
        gc.collect(); torch.cuda.empty_cache()

if __name__=="__main__":
    main()
