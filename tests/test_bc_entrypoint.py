"""Check the training orchestration with fake trainers, without importing torch."""
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType
import pytest
ROOT=Path(__file__).resolve().parents[1]


def test_bc_wrapper_checkpoint_schedule(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    for name in ("cache", "budget", "design"):
        (cache / f"{name}.json").write_text(json.dumps({"updates": 5}))
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "fpl_policy.json").write_text("{}")
    output = tmp_path / "output"
    calls = []

    class Training:
        def __init__(self, root, folder, arm, store):
            assert root == cache and folder == output and arm == "A"
            self.step = 0
            self.epsteps = 3

        def update(self):
            self.step += 1
            return {"bc_loss": 0.1}

        def save(self):
            calls.append(("save", self.step))
            return output / "checkpoints" / f"step-{self.step:06d}"

    def validate(trainer, checkpoint, milestone):
        assert checkpoint == output / "checkpoints" / f"step-{trainer.step:06d}"
        calls.append(("validate", trainer.step, milestone))

    training = ModuleType("distillation.overnight.training")
    training.Training = Training
    training.event = lambda *args, **kwargs: None
    cache_module = ModuleType("distillation.overnight.cache")
    cache_module.Store = lambda root: object()
    monkeypatch.setitem(sys.modules, training.__name__, training)
    monkeypatch.setitem(sys.modules, cache_module.__name__, cache_module)
    monkeypatch.setattr(sys, "argv", [
        "train_english_bc.py", "--cache-root", str(cache), "--checkpoint", str(teacher),
        "--output", str(output), "--steps", "5", "--save-every", "2",
    ])
    module_name = "bc_entrypoint_under_test"
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "scripts/train_english_bc.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "validate_checkpoint", validate)
    module.main()

    # Step 3 ends an epoch, step 5 ends the run, and steps 2 and 4 are periodic saves.
    expected = [(0, True), (2, False), (3, True), (4, False), (5, False)]
    assert calls == [event for step, milestone in expected for event in (
        ("save", step), ("validate", step, milestone),
    )]


def test_missing_bc_cache_fails_before_model_import(tmp_path,monkeypatch):
    monkeypatch.setattr(sys,'argv',['train_english_bc.py','--cache-root',str(tmp_path/'missing'),
                                  '--checkpoint',str(tmp_path),'--output',str(tmp_path/'output')])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT/'scripts/train_english_bc.py'),run_name='__main__')
    assert e.value.code==2
