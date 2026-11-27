import os, sys, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fv import load_config
from fv.data import make_sample, load_sample, load_split
from fv.llm import build_models
from fv import graph
import run
from tests.fake import Fake

def setup(tmp):
    cfg = load_config()
    cfg["cache_dir"] = os.path.join(tmp, "cache"); cfg["out_dir"] = os.path.join(tmp, "out")
    for k in ("cache_dir", "out_dir"): os.makedirs(cfg[k], exist_ok=True)
    for m in cfg["models"].values(): m.update(rpm=10**6, tpm=10**9, tpd=10**12, rpd=10**9)
    make_sample(cfg)
    recs = load_split(cfg, "dev") + load_split(cfg, "test")
    return cfg, Fake(recs)

def test_graph():
    out = {"claims": [{"id": "c1", "type": "FACT", "value": "1,200", "source_ref": "r1"},
                      {"id": "c2", "type": "FACT", "value": "(300)", "source_ref": "[t2]"},
                      {"id": "c3", "type": "CALC", "expr": "(c1 + c2) / c1", "depends_on": []}],
           "final_claim": "c3"}
    by, order, fin = graph.validate(out, {"r1", "t2"})
    v = graph.execute(by, order)
    assert abs(v["c3"] - 0.75) < 1e-9, v
    assert graph.execute(by, order, {"c1": 900})["c3"] == 0.6666666666666666
    assert graph.descendants(by, "c1") == {"c3"}
    for bad in ["__import__('os')", "c1.real", "[c1]", "c1 if c1 else c2"]:
        try: graph.safe_eval(bad, {"c1": 1, "c2": 2}); raise AssertionError(bad)
        except graph.GraphError: pass
    print("graph ok")

def test_systems():
    tmp = tempfile.mkdtemp()
    try:
        cfg, fake = setup(tmp)
        models, cache = build_models(cfg, fake=fake)
        s1, s2 = run.run_systems(cfg, "dev", models)
        a1 = run.summary(s1, "S1"); a2 = run.summary(s2, "S2")
        n_calls = fake.calls
        models, cache = build_models(cfg, fake=fake)   # fresh cache object, same files
        run.run_systems(cfg, "dev", models)
        assert fake.calls == n_calls, "second run must be served from the cache"
        print("cache resume ok; calls", n_calls)
        assert 0.4 < a2 < 0.95, a2
    finally:
        shutil.rmtree(tmp)

if __name__ == "__main__":
    test_graph(); test_systems()
