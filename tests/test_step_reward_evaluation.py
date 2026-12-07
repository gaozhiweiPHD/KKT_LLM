"""Checks for held-out sampling, certificate validation, and inference-seed clustering."""
import copy
import json
from types import SimpleNamespace
import importlib.util
from pathlib import Path
import pytest
from kkt_agent.qp_generator import generate_qp
from kkt_agent.active_set_env import ActiveSetEnv
from kkt_agent.io import read_jsonl

def load_script(name):
    path=Path(__file__).resolve().parents[1]/"scripts"/(name+".py")
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def test_selection_balances_ood_and_is_reproducible(tmp_path, monkeypatch):
    mod=load_script("evaluate_step_reward_ablation")
    # Sampling needs identifiers and strata, not downloaded QPs or adapters.
    monkeypatch.chdir(tmp_path)
    data=tmp_path/"data"; data.mkdir()
    ids=[f"id-{i}" for i in range(256)]
    metadata=[dict(problem_id=f"ood-{i}", n=12 if i<128 else 16) for i in range(256)]
    (data/"test_id.jsonl").write_text(json.dumps(ids))
    (data/"test_ood.jsonl").write_text(json.dumps(metadata))
    monkeypatch.setattr(mod, "load_qps", lambda path: [SimpleNamespace(problem_id=k) for k in ids])
    monkeypatch.setattr(mod, "read_jsonl", lambda path: iter(metadata))
    first=mod.prepare(tmp_path,128)
    assert mod.prepare(tmp_path,128)==first
    metadata={r["problem_id"]:r for r in metadata}
    assert len(set(first["test_id"]))==len(set(first["test_ood"]))==128
    assert sum(metadata[k]["n"]==12 for k in first["test_ood"])==64
    assert sum(metadata[k]["n"]==16 for k in first["test_ood"])==64
    assert set(first["source_hashes"])=={"test_id","test_ood"}


def test_final_verifier_rejects_false_success():
    mod=load_script("evaluate_step_reward_ablation")
    q,_,_=generate_qp(19)
    env=ActiveSetEnv(q); env.step("STOP")
    assert not env.success
    history=copy.deepcopy(env.history)
    history[-1]["candidate"]={"x":env.solution.x.tolist(),"lambda":env.solution.lam.tolist()}
    rec=mod.finish_record(env.record(),history,q)
    assert rec["certificate_rechecked"]
    rec["success"]=True
    with pytest.raises(AssertionError): mod.finish_record(rec,history,q)

def test_bootstrap_clusters_repeated_inference_seeds():
    mod=load_script("report_step_reward_ablation")
    a=[dict(problem_id=str(i),success=s) for i,s in enumerate([1,1,0,0])]
    b=[dict(problem_id=str(i),success=s) for i,s in enumerate([0,1,1,0])]
    original=mod.paired_bootstrap(a,b,"success")
    repeated=mod.paired_bootstrap(a+a,b+b,"success")
    assert original==repeated and original["n_paired_problems"]==4
    equal=mod.paired_bootstrap(a,a,"success")
    assert equal["ci95"]==[0.,0.]
