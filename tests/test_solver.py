"""求解器单元测试：相似度、可行性、匈牙利最优、同分上下界、锁定、词典序优先。"""

from __future__ import annotations

import itertools

import pytest

from app import solver


def _brute_force(new_w, old_w, counts, threshold, locks, sum_idx):
    """枚举排列的参考实现，仅测试用（n<=4）。"""
    n = len(new_w)
    sim = solver.similarity_matrix(new_w, old_w)
    lock_set = set(locks)
    best_sim = -1
    best = []
    for perm in itertools.permutations(range(n)):
        pairs = list(enumerate(perm))
        if any(sim[i, j] < threshold for i, j in pairs):
            continue
        if not set(lock_set).issubset(set(pairs)):
            continue
        s = int(sum(sim[i, j] for i, j in pairs))
        c = sum(counts[i] for i, j in pairs if j in set(sum_idx))
        if s > best_sim:
            best_sim, best = s, [(c, list(perm))]
        elif s == best_sim:
            best.append((c, list(perm)))
    if not best:
        return None
    counts_vals = [c for c, _ in best]
    return best_sim, min(counts_vals), max(counts_vals)


def test_similarity_is_histogram_intersection():
    sim = solver.similarity_matrix([[700, 300]], [[600, 400]])
    assert sim.tolist() == [[min(700, 600) + min(300, 400)]]


def test_infeasible_threshold_and_bad_lock_reasons():
    new_w = [[1000, 0], [0, 1000]]
    old_w = [[900, 100], [100, 900]]
    # 阈值 950：任何边都不达标。
    r = solver.solve(new_w, old_w, [10, 20], 950, [], [0])
    assert not r.feasible and "下限" in r.reason
    # 锁定边 (0 -> 1) 相似度只有 100，低于阈值 500。
    r = solver.solve(new_w, old_w, [10, 20], 500, [(0, 1)], [0])
    assert not r.feasible and "锁定边" in r.reason


def test_tie_optimal_matchings_produce_bounds():
    # 所有主题权重完全相同 -> 任意配对总相似度都是 2000（全部同分最优），
    # 但落入合计集合 O1 的篇数随配对不同：10 或 90。
    new_w = [[500, 500], [500, 500]]
    old_w = [[500, 500], [500, 500]]
    counts = [10, 90]
    r = solver.solve(new_w, old_w, counts, 0, [], sum_old_indices=[0])
    assert r.feasible
    assert r.total_similarity == 2000
    assert r.min_article_count_sum == 10   # N1(10)->O1, N2(90)->O2
    assert r.max_article_count_sum == 90   # N2(90)->O1, N1(10)->O2
    # 两套配对都真实达到最优相似度。
    for mapping in (r.min_assignment, r.max_assignment):
        assert sum(r.sim_matrix[i][mapping[i]] for i in range(2)) == 2000
    # 与暴力枚举一致。
    bf = _brute_force(new_w, old_w, counts, 0, [], [0])
    assert (r.total_similarity, r.min_article_count_sum, r.max_article_count_sum) == bf


def test_equal_bounds_when_topic_weights_identical():
    # N1、N2 权重完全相同，合计集合为全部旧主题 -> 任意最优配对篇数合计恒等。
    new_w = [[500, 500], [500, 500]]
    old_w = [[500, 500], [500, 500]]
    r = solver.solve(new_w, old_w, [30, 70], 0, [], [0, 1])
    assert r.feasible
    assert r.min_article_count_sum == r.max_article_count_sum == 100


def test_lock_is_forced_and_matches_brute_force():
    new_w = [[750, 200, 50], [120, 750, 130], [60, 120, 820], [350, 450, 200]]
    old_w = [[800, 150, 50], [100, 800, 100], [50, 100, 850], [400, 400, 200]]
    counts = [120, 80, 60, 40]
    locks = [(2, 2)]
    r = solver.solve(new_w, old_w, counts, 600, locks, sum_old_indices=[0, 1])
    assert r.feasible
    assert r.min_assignment[2] == 2 and r.max_assignment[2] == 2
    for mapping in (r.min_assignment, r.max_assignment):
        assert len(set(mapping)) == 4  # 一对一
        assert all(r.sim_matrix[i][mapping[i]] >= 600 for i in range(4))
    bf = _brute_force(new_w, old_w, counts, 600, locks, [0, 1])
    assert (r.total_similarity, r.min_article_count_sum, r.max_article_count_sum) == bf


def test_lexicographic_priority_similarity_beats_count():
    # 存在一个相似度略低但篇数更“好看”的配对，验证相似度始终优先。
    new_w = [[900, 100], [100, 900]]
    old_w = [[899, 101], [101, 899]]
    counts = [1, 1]
    r = solver.solve(new_w, old_w, counts, 0, [], [0])
    # 对角配对相似度 = 999+999 = 1998；反对角 = 201+201 = 402。
    assert r.total_similarity == 1998
    assert r.min_assignment == [0, 1]


def test_n16_runs_in_polynomial_time_without_enumeration():
    # 16 主题，16! 无法枚举；匈牙利应为毫秒级。
    import time

    n, w = 16, 64
    base = [[(1000 // w if k < w else 0) for k in range(w)] for _ in range(n)]
    for row in base:
        diff = 1000 - sum(row)
        row[0] += diff
    new_w = [row[:] for row in base]
    old_w = [row[:] for row in base]
    t0 = time.perf_counter()
    r = solver.solve(new_w, old_w, [1] * n, 1, [], list(range(n)))
    elapsed = time.perf_counter() - t0
    assert r.feasible and r.total_similarity == 1000 * n
    assert elapsed < 5.0


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_small_cases_against_brute_force(seed):
    import random

    rng = random.Random(seed)
    n = rng.randint(2, 4)
    wcount = 3

    def _random_topic():
        cuts = sorted(rng.sample(range(1, 1000), wcount - 1))
        parts = [cuts[0], *[b - a for a, b in zip(cuts, cuts[1:])], 1000 - cuts[-1]]
        rng.shuffle(parts)
        return parts

    new_w = [_random_topic() for _ in range(n)]
    old_w = [_random_topic() for _ in range(n)]
    counts = [rng.randint(0, 50) for _ in range(n)]
    threshold = rng.choice([0, 200, 500, 900])
    locks = []
    if rng.random() < 0.5 and n >= 2:
        i = rng.randrange(n)
        j = rng.randrange(n)
        locks = [(i, j)]
    sum_idx = rng.sample(range(n), rng.randint(1, n))
    r = solver.solve(new_w, old_w, counts, threshold, locks, sum_idx)
    bf = _brute_force(new_w, old_w, counts, threshold, locks, sum_idx)
    if bf is None:
        assert not r.feasible
    else:
        assert r.feasible
        assert (r.total_similarity, r.min_article_count_sum, r.max_article_count_sum) == bf
