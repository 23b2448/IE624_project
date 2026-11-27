import os, sys, tempfile, shutil, argparse, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fv.llm import build_models
from fv import stages
import run
from tests.test_systems import setup

def main(split="test"):
    tmp = tempfile.mkdtemp()
    try:
        cfg, fake = setup(tmp)
        models, _ = build_models(cfg, fake=fake)
        run.run_systems(cfg, split, models)
        a = argparse.Namespace(split=split, n=None)
        stages.cmd_verify(cfg, a, models=models)
        n = fake.calls
        stages.cmd_verify(cfg, a, models=build_models(cfg, fake=fake)[0])
        assert fake.calls == n, "verify must resume from cache"
        stages.cmd_live(cfg, argparse.Namespace(split=split, n=5))
        n = fake.calls
        stages.cmd_inject(cfg, a, models=build_models(cfg, fake=fake)[0])
        print("inject new calls:", fake.calls - n)
        stages.cmd_verify3q(cfg, argparse.Namespace(split=split, n=None, v3_model=None), models=build_models(cfg, fake=fake)[0])
        stages.cmd_score(cfg, a)
        print(sorted(os.listdir(os.path.join(cfg["out_dir"], split))))
        shutil.copytree(os.path.join(cfg["out_dir"], split), "/home/claude/fake_out", dirs_exist_ok=True)
    finally:
        shutil.rmtree(tmp)

if __name__ == "__main__":
    main()
