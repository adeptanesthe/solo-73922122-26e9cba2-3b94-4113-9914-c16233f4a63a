"""停用词试算求解器单测：暴力枚举对照、同分交人工、字典序取舍、无解与 18 词上限。"""

from __future__ import annotations

import itertools

import pytest

from app import trial


def _verdict(sample, topics, blocked):
    det = trial.determine(trial.score_sample(sample, topics, set(blocked)))
    return det


def _brute_force(samples, verified, must, topics, max_terms=18):
    """枚举全部词子集的参考实现（仅小规模测试用）。"""
    n, w = len(samples), len(samples[0])
    orig = [_verdict(samples[i], topics, set()) for i in range(n)]
    constrained = [
        i
        for i in range(n)
        if must[i]
        or (not orig[i].manual_review and orig[i].assigned_topic == verified[i])
    ]

    def ok(blocked):
        for i in constrained:
            det = _verdict(samples[i], topics, blocked)
            if det.manual_review or det.assigned_topic != verified[i]:
                return False
        return True

    for k in range(0, min(w, max_terms) + 1):
        feasible = [c for c in itertools.combinations(range(w), k) if ok(c)]
        if feasible:
            # 字典序规则：第一个取舍不同的位置优先“屏蔽该词”。
            return k, list(min(feasible))
    return None


def test_similarity_is_histogram_intersection_and_skips_blocked():
    sample = [200, 300, 500]
    topics = [[200, 400, 400], [100, 100, 800]]
    # 逐词取较小值求和。
    scores = trial.score_sample(sample, topics)
    assert scores.tolist() == [200 + 300 + 400, 100 + 100 + 500]
    # 跳过第 2 个词后重算。
    blocked = trial.score_sample(sample, topics, {1})
    assert blocked.tolist() == [200 + 400, 100 + 500]


def test_tie_goes_to_manual_review():
    topics = [[500, 500], [500, 500]]
    det = trial.determine(trial.score_sample([1000, 0], topics))
    assert det.manual_review and det.assigned_topic is None
    assert det.tied_topics == [0, 1]


def test_minimal_blocklist_resolves_tie_by_earliest_word():
    # N1 与 N3 同分 800；屏蔽“赛事”(词0) 或“活动”(词1) 都能纠偏，
    # 按字典序规则应选词表更靠前的“赛事”。
    topics = [
        [0, 0, 600, 300, 100],
        [0, 0, 100, 700, 200],
        [0, 0, 250, 250, 500],
        [400, 400, 100, 50, 50],
    ]
    samples = [[200, 200, 300, 250, 50]]
    r = trial.solve_stopwords(samples, [0], [True], topics)
    assert r.feasible and r.blocked_indices == [0] and r.min_required_terms == 1


def test_original_correct_samples_must_stay_correct():
    # S2 原先就分对 N2；屏蔽某个词会把它弄错，因此该词不能被选。
    topics = [
        [600, 400, 0, 0],
        [100, 800, 100, 0],
        [0, 0, 500, 500],
    ]
    samples = [
        [400, 600, 0, 0],   # 分对 N1? 见下
        [100, 800, 100, 0],
    ]
    verified = [0, 1]
    must = [False, False]
    r = trial.solve_stopwords(samples, verified, must, topics)
    assert r.feasible
    for i in range(len(samples)):
        det = _verdict(samples[i], topics, set(r.blocked_indices))
        assert not det.manual_review and det.assigned_topic == verified[i]


def test_infeasible_when_no_word_can_break_tie():
    # 核实主题 N1 与竞争主题 N2 在每个词上都不落后，屏蔽任何词都无法让 N1 严格领先。
    topics = [[300, 300, 400], [300, 300, 400], [0, 0, 1000]]
    samples = [[100, 100, 800]]
    r = trial.solve_stopwords(samples, [0], [True], topics)
    assert not r.feasible and r.reason_code == "no_feasible_blocklist"
    assert r.unfixable and r.unfixable[0].competitor_indices == [1]


def test_cap_exceeded_reports_required_terms():
    topics = [
        [246, 246, 248, 260],
        [250, 250, 246, 254],
        [0, 0, 0, 1000],
    ]
    samples = [[250, 250, 250, 250]]
    r = trial.solve_stopwords(samples, [0], [True], topics, max_terms=1)
    assert not r.feasible and r.reason_code == "term_limit_exceeded"
    assert r.min_required_terms == 2


def test_cap_at_18_terms_is_enforced():
    assert trial.MAX_BLOCKED_TERMS == 18
    # 20 个词：样稿在 19 个词上与竞争主题打平、仅最后一个词偏少。
    # 屏蔽 19 个词恰好补回 19 分；共需 19 个，超过上限 18。
    s = [50] * 20
    v = [49] * 19 + [69]
    t = [50] * 18 + [51] + [49]
    assert sum(s) == sum(v) == sum(t) == 1000
    r = trial.solve_stopwords([s], [0], [True], [v, t])
    assert not r.feasible and r.reason_code == "term_limit_exceeded"
    assert r.min_required_terms == 19
    # 放宽上限到 19 则有解，且正好 19 个词。
    r19 = trial.solve_stopwords([s], [0], [True], [v, t], max_terms=19)
    assert r19.feasible and r19.blocked_indices == list(range(19))


@pytest.mark.parametrize("seed", range(6))
def test_random_cases_match_brute_force(seed):
    import random

    rng = random.Random(seed)
    n_topics = rng.randint(2, 3)
    w = rng.randint(3, 6)
    n_samples = rng.randint(1, 3)

    def _random_weights():
        cuts = sorted(rng.sample(range(1, 1000), w - 1))
        parts = [cuts[0]] + [b - a for a, b in zip(cuts, cuts[1:])] + [1000 - cuts[-1]]
        rng.shuffle(parts)
        return parts

    topics = [_random_weights() for _ in range(n_topics)]
    samples = [_random_weights() for _ in range(n_samples)]
    verified = [rng.randrange(n_topics) for _ in range(n_samples)]
    must = [rng.random() < 0.5 for _ in range(n_samples)]

    got = trial.solve_stopwords(samples, verified, must, topics)
    expected = _brute_force(samples, verified, must, topics)
    if expected is None:
        assert not got.feasible
    else:
        _, indices = expected
        assert got.feasible and got.blocked_indices == indices


def test_no_constrained_samples_needs_zero_terms():
    # 没有任何“必须纠正”或“原先分对”的样稿 -> 屏蔽 0 个词即可。
    topics = [[500, 500], [500, 500]]
    samples = [[1000, 0]]
    r = trial.solve_stopwords(samples, [0], [False], topics)
    assert r.feasible and r.blocked_indices == [] and r.min_required_terms == 0
