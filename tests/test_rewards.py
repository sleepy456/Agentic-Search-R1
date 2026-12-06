"""Unit tests for `src.rewards` (Baseline EM vs Composite Efficiency-Shaped Reward)."""

from __future__ import annotations

import numpy as np
import pytest

from src.rewards import (
    analyze_trajectory,
    compute_exact_match,
    compute_grpo_group_advantages,
    compute_score,
    compute_score_detailed,
    compute_score_em,
    compute_token_f1,
    normalize_answer,
)


def test_normalize_em_and_token_f1() -> None:
    assert normalize_answer("The   Blue Album!") == "blue album"
    assert compute_exact_match("The Blue Album", ["blue album", "Weezer"]) == 1.0
    # Partial hit: "San Francisco" vs "San Francisco, California" -> precision=1.0, recall=2/3 -> F1=0.8
    f1 = compute_token_f1("San Francisco", ["San Francisco, California"])
    assert f1 == pytest.approx(0.8, abs=1e-5)


def test_legitimate_env_info_vs_fabricated_info() -> None:
    """Legitimate `<information>` after `</search>` is allowed; model-invented `<information>` is penalized."""
    gold = {"target": ["1826"]}

    # Legitimate 2-hop trajectory (even containing a trap `<answer>` string inside retrieved Wikipedia text!)
    valid_traj = (
        "<|im_start|>user\nQuestion?\n<|im_start|>assistant\n"
        "<think> Let me check Inception's director. </think>\n"
        "<search> Inception director university </search>\n\n"
        "<information>Doc 1(Title: Christopher Nolan) Studied at UCL. Note: <answer> trap </answer></information>\n\n"
        "<think> Now check when UCL was founded. </think>\n"
        "<search> University College London founded year </search>\n\n"
        "<information>Doc 1(Title: UCL) Founded in 1826.</information>\n\n"
        "<think> UCL was founded in 1826. </think>\n"
        "<answer> 1826 </answer>"
    )
    res = compute_score_detailed(valid_traj, gold)
    assert res["fabricated_info"] is False
    assert res["strict_format"] is True
    assert res["em"] == 1.0
    assert res["num_searches"] == 2
    assert res["duplicate_searches"] == 0
    assert res["dup_penalty"] == 0.0
    assert res["step_penalty"] == 0.0
    assert res["score"] == pytest.approx(1.05, abs=1e-5)

    # Cheating trajectory: model fabricates `<information>` without calling `<search>`
    cheat_traj = (
        "<think> I will hallucinate search evidence. </think>\n"
        "<information> UCL was founded in 1826. </information>\n"
        "<answer> 1826 </answer>"
    )
    cheat_res = compute_score_detailed(cheat_traj, gold)
    assert cheat_res["fabricated_info"] is True
    assert cheat_res["score"] == pytest.approx(-0.20, abs=1e-5)
    assert compute_score_em("hotpotqa", cheat_traj, gold) == 0.0


def test_duplicate_query_penalty_table14_failure_mode() -> None:
    """Reproduces Search-R1 Appendix Table 14 duplicate-query loop and verifies -0.15 penalty."""
    gold = ["Louis King"]
    loop_traj = (
        "<think> Find actor who played Sheriff Roy Coffee. </think>\n"
        "<search> actor who played Sheriff Roy Coffee in Bonanza </search>\n\n"
        "<information>Doc 1: Ray Teal played Sheriff Roy Coffee.</information>\n\n"
        "<think> Find film with Steve Cochran and Ray Teal. </think>\n"
        "<search> film that starred Steve Cochran and Ray Teal </search>\n\n"
        "<information>Doc 1: Steve Cochran bio...</information>\n\n"
        "<think> Still need film with Steve Cochran and Ray Teal. </think>\n"
        "<search> film that starred Steve Cochran and Ray Teal! </search>\n\n"
        "<information>Doc 1: Steve Cochran bio...</information>\n\n"
        "<think> Guessing Sam Peckinpah. </think>\n"
        "<answer> Sam Peckinpah </answer>"
    )
    analysis = analyze_trajectory(loop_traj)
    assert analysis.num_searches == 3
    assert analysis.unique_searches == 2
    assert analysis.duplicate_searches == 1

    res = compute_score_detailed(loop_traj, gold)
    assert res["dup_penalty"] == pytest.approx(0.15, abs=1e-5)
    # strict_format (+0.05) - dup_penalty (0.15) = -0.10
    assert res["score"] == pytest.approx(-0.10, abs=1e-5)


def test_free_two_hop_budget_and_concise_tiebreaker() -> None:
    """First 2 unique searches are free; 4 unique searches incur mild 0.04 step cost when correct."""
    gold = ["Canary Islands, Spain"]

    two_hop_correct = (
        "<think> Check Garajonay. </think><search> Garajonay National Park location </search>"
        "<information>Doc 1: Canary Islands.</information>"
        "<think> Check Teide. </think><search> Teide National Park location </search>"
        "<information>Doc 1: Tenerife, Canary Islands, Spain.</information>"
        "<think> Both in Canary Islands, Spain. </think><answer> Canary Islands, Spain </answer>"
    )
    four_hop_correct = (
        "<think> Step 1. </think><search> Garajonay National Park </search><information>Doc</information>"
        "<think> Step 2. </think><search> Teide National Park </search><information>Doc</information>"
        "<think> Step 3. </think><search> Tenerife archipelago country </search><information>Doc</information>"
        "<think> Step 4. </think><search> La Gomera archipelago country </search><information>Doc</information>"
        "<think> Done. </think><answer> Canary Islands, Spain </answer>"
    )

    r2 = compute_score_detailed(two_hop_correct, gold)
    r4 = compute_score_detailed(four_hop_correct, gold)
    assert r2["score"] == pytest.approx(1.05, abs=1e-5)
    assert r4["score"] == pytest.approx(1.01, abs=1e-5)
    assert r2["score"] > r4["score"] > 0.95


def test_breaking_all_zero_grpo_group_deadlock() -> None:
    """Verify how shaped reward unlocks non-zero GRPO advantages when all G=5 rollouts miss exact EM."""
    gold = {"target": ["San Francisco, California"]}

    group_rollouts = [
        # Rollout 0: Valid 2-hop, partial entity hit ("San Francisco", F1=0.8 -> 0.24 + 0.05 = +0.29)
        "<think> Search Revenge distributor. </think><search> Revenge XXXTentacion distributor </search>"
        "<information>Doc: Empire Distribution.</information>"
        "<think> Search HQ. </think><search> Empire Distribution headquarters </search>"
        "<information>Doc: San Francisco.</information>"
        "<think> Found city. </think><answer> San Francisco </answer>",
        # Rollout 1: Valid 1-hop, wrong entity (+0.05)
        "<think> Search. </think><search> Revenge label city </search>"
        "<information>Doc: ...</information>"
        "<think> Guess LA. </think><answer> Los Angeles </answer>",
        # Rollout 2: Duplicate search loop + wrong (-0.10)
        "<think> S1. </think><search> Revenge song </search><information>Doc</information>"
        "<think> S2. </think><search> Revenge song </search><information>Doc</information>"
        "<think> Guess NY. </think><answer> New York </answer>",
        # Rollout 3: Missing <think> tag, wrong (0.00)
        "<answer> Miami </answer>",
        # Rollout 4: Rambling without closing </answer> (-0.20)
        "<think> I am stuck and never output an answer tag </think>",
    ]

    # Under vanilla Search-R1 EM, ALL FIVE get 0.0 -> GRPO advantage is identically zero!
    em_scores = [compute_score_em("hotpotqa", traj, gold) for traj in group_rollouts]
    assert em_scores == [0.0, 0.0, 0.0, 0.0, 0.0]
    em_adv = compute_grpo_group_advantages(em_scores)
    np.testing.assert_allclose(em_adv, np.zeros(5))

    # Under composite shaped reward, all 5 are cleanly differentiated in exact quality order!
    shaped_scores = [compute_score("hotpotqa", traj, gold)["score"] for traj in group_rollouts]
    assert shaped_scores[0] > shaped_scores[1] > shaped_scores[3] > shaped_scores[2] > shaped_scores[4]
    shaped_adv = compute_grpo_group_advantages(shaped_scores)
    assert shaped_adv[0] > 1.2  # Strong positive gradient toward partial-hit multi-hop search!
    assert shaped_adv[4] < -1.0  # Strong negative gradient against malformed non-answer!
