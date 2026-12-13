import json

import pytest

from src.data import load_config
from src.grpo_pilot_analyze import STEP0, analyze, mcnemar_exact, select_lr
from src.train_grpo import grpo_run_name


def test_mcnemar_exact():
    a = {str(i): i < 10 for i in range(20)}
    assert mcnemar_exact(a, a) == {"only_first": 0, "only_second": 0, "p": 1.0}
    b = {str(i): False for i in range(20)}
    t = mcnemar_exact(a, b)
    assert t["only_first"] == 10 and t["only_second"] == 0 and t["p"] == pytest.approx(2 / 2**10)
    # 6 vs 2 discordant: two-sided exact p = 2 * P(X <= 2 | n=8) = 2 * 37/256
    c = {str(i): i < 6 for i in range(8)}
    d = {str(i): i >= 6 for i in range(8)}
    assert mcnemar_exact(c, d)["p"] == pytest.approx(2 * 37 / 256)
    with pytest.raises(ValueError):
        mcnemar_exact({"x": True}, {"y": True})


def entry(lr, correct, full=0.1):
    return {"lr": lr, "first_move_acc": sum(correct.values()) / len(correct), "full_solution_acc": full,
            "correct": correct}


def test_select_lr_clear_winner():
    n = 100
    hi = {str(i): i < 60 for i in range(n)}
    lo = {str(i): i < 20 for i in range(n)}
    s = select_lr([entry(1e-5, lo), entry(3e-5, hi), entry(3e-6, lo)], 0.05)
    assert s["top"] == 3e-5 and s["separated"] and s["chosen_lr"] == 3e-5


def test_select_lr_tie_goes_to_lower_lr():
    n = 100
    a = {str(i): i < 30 for i in range(n)}
    b = {str(i): i < 28 for i in range(n)}
    s = select_lr([entry(3e-5, a), entry(1e-5, b), entry(3e-6, {str(i): False for i in range(n)})], 0.05)
    assert s["top"] == 3e-5 and not s["separated"] and s["chosen_lr"] == 1e-5


def test_select_lr_full_solution_breaks_exact_ties():
    n = 50
    a = {str(i): i < 10 for i in range(n)}
    b = {str(i): 5 <= i < 15 for i in range(n)}
    s = select_lr([entry(3e-6, a, full=0.05), entry(1e-5, b, full=0.08)], 0.05)
    assert s["ranking"] == [1e-5, 3e-6] and s["top"] == 1e-5
    assert s["chosen_lr"] == 3e-6  # not separated -> the lower LR of the top two


def _write_eval(d, correct, illegal=0.1):
    d.mkdir(parents=True)
    with open(d / "puzzles.jsonl", "w") as f:
        for pid, c in correct.items():
            f.write(json.dumps({"PuzzleId": pid, "first_move_correct": c}) + "\n")
    acc = sum(correct.values()) / len(correct)
    (d / "metrics.json").write_text(json.dumps({
        "first_move_acc": acc, "full_solution_acc": acc / 2, "illegal_rate": illegal, "unparseable_rate": 0.0,
        "first_move_illegal_rate": illegal, "first_move_unparseable_rate": 0.0, "n_puzzles": len(correct)}))


def test_analyze_end_to_end(tmp_path):
    cfg = load_config("configs/grpo.yaml")
    cfg["pilot"]["results_dir"] = str(tmp_path)
    n = 100
    accs = {3e-6: (25, 26), 1e-5: (30, 45), 3e-5: (28, 30)}
    for lr, (a250, a500) in accs.items():
        d = tmp_path / grpo_run_name("binary", lr, 0, pilot=True)
        _write_eval(d / "step-250" / "dev", {str(i): i < a250 for i in range(n)})
        _write_eval(d / "step-500" / "dev", {str(i): i < a500 for i in range(n)})
        (d / "log_history.json").write_text(json.dumps(
            [{"step": s, "reward": -0.4 + s / 1000, "grad_norm": 0.3} for s in (1, 2, 3)] + [{"train_runtime": 1}]))
        (d / "timing.json").write_text(json.dumps({"steps": [
            {"step": s, "case_frac": {"solution": 0.3, "checkmate": 0.0, "incorrect": 0.5, "illegal": 0.2}}
            for s in (1, 2, 3)]}))
        (d / "prompt_ids.jsonl").write_text("".join(json.dumps({"step": s, "prompt_ids": [f"p{s}"]}) + "\n"
                                                    for s in (1, 2, 3)))
    _write_eval(tmp_path / STEP0 / "dev", {str(i): i < 25 for i in range(n)})
    s = analyze(cfg)
    assert s["selection"]["chosen_lr"] == 1e-5 and s["selection"]["separated"]
    assert s["prompt_order"] == {"checked": True, "common_steps": 3, "steps_differing": [], "identical": True}
    assert s["step_count_flags"]["dev_change_first_to_last_step"]["fell_significantly"] is False
    assert s["step0_sft"]["first_move_acc"] == 0.25
    assert s["runs"]["1e-05"]["diagnostics"]["illegal_frac_last50"] == pytest.approx(0.2)
    assert (tmp_path / "summary.json").exists() and (tmp_path / "curves.csv").read_text().startswith("lr,step")
