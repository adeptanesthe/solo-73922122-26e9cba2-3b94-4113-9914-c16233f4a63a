"""核心求解模块。

算法说明（不枚举排列）：

1. 相似度矩阵
   sim(i, j) = sum_w min(new_weight[i][w], old_weight[j][w])，即直方图交。

2. 可行性
   边 (i, j) 可用当且仅当 sim(i, j) >= 阈值，且不与人工锁定冲突。
   用二分图匹配（Kuhn 增广路，O(n^3) 等价多项式算法）判断是否存在
   完整一对一配对，并强制包含全部锁定边。

3. 最优配对（最大化总相似度）
   对 n*n 代价矩阵跑 scipy.optimize.linear_sum_assignment（匈牙利算法，
   O(n^3)），不可用边取极大代价 INF。这是带权二部指派的标准多项式解法。

4. 最优配对下的专题总篇数上下界
   业务口径：只合计被配对到指定旧主题集合 S 的那些新主题篇数。
   注意每个新主题在任意完整配对中都恰好出现一次，因此“全部新主题篇数和”
   是与配对无关的常数，真正随配对变化的是落入 S 的篇数合计：
       articles_sum(P) = sum_i counts[i] * [P(i) 属于 S]
   在“总相似度最大”的前提下，分别最小化 / 最大化该二次目标。
   采用词典序单矩阵指派：
       cost = -K * sim + secondary      （求最小篇数）
       cost = -K * sim - secondary      （求最大篇数）
   其中 secondary[i, j] = counts[i] *（旧主题 j 是否在合计集合 S）。
   取 K = 1 + 二次目标的最大可能取值，保证相似度每多 1 分的收益压过任意
   篇数差异，于是一次指派即可同时实现“先最大化相似度，再优化篇数”，
   不需要枚举任何排列，也不需要枚举全部最优解。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

# 篇数总和上限 1_000_000（业务约束），K 取其 +1 即可保证词典序严格优先。
COUNT_SUM_MAX = 1_000_000
LEX_K = COUNT_SUM_MAX + 1
# 不可用边的大代价。所有真实代价绝对值不超过 LEX_K * 1000 + 1e6 ≈ 1e12，
# 取 1e15 远大于任意可行指派的总代价。
INF = 10**15


def similarity_matrix(new_weights: list[list[int]], old_weights: list[list[int]]) -> np.ndarray:
    """逐词取较小权重求和（直方图交）。"""
    new_arr = np.asarray(new_weights, dtype=np.int64)
    old_arr = np.asarray(old_weights, dtype=np.int64)
    # (n_new, 1, W) 与 (1, n_old, W) 广播取 min 后按词维求和。
    return np.minimum(new_arr[:, None, :], old_arr[None, :, :]).sum(axis=2)


def _allowed_edges(
    sim: np.ndarray,
    threshold: int,
    locks: list[tuple[int, int]],
    n_new: int,
    n_old: int,
) -> np.ndarray:
    """构造布尔可用矩阵：满足阈值且不与锁定冲突。

    锁定边本身也要满足阈值；若锁定边不达标，矩阵会把它置为 False，
    后续匹配必然失败，由调用方据此拒绝。
    """
    allowed = sim >= threshold
    locked_new: set[int] = set()
    locked_old: set[int] = set()
    for ni, oi in locks:
        locked_new.add(ni)
        locked_old.add(oi)
    # 被锁定的新主题只能走锁定边、被锁定的旧主题只能接锁定边。
    for ni in range(n_new):
        if ni in locked_new:
            allowed[ni, :] = False
    for oi in range(n_old):
        if oi in locked_old:
            allowed[:, oi] = False
    for ni, oi in locks:
        allowed[ni, oi] = bool(sim[ni, oi] >= threshold)
    return allowed


def _has_perfect_matching(allowed: np.ndarray) -> bool:
    """Kuhn 增广路判断二分图是否存在完整匹配（多项式算法，非枚举）。"""
    n_new, n_old = allowed.shape
    match_old = [-1] * n_old  # 每个旧主题当前匹配到的新主题

    def dfs(u: int, seen: list[bool]) -> bool:
        for v in range(n_old):
            if allowed[u, v] and not seen[v]:
                seen[v] = True
                if match_old[v] == -1 or dfs(match_old[v], seen):
                    match_old[v] = u
                    return True
        return False

    for u in range(n_new):
        seen = [False] * n_old
        if not dfs(u, seen):
            return False
    return True


@dataclass
class AssignmentResult:
    feasible: bool
    reason: str | None
    # assignment: 新主题下标 -> 旧主题下标（长度 n 的列表）
    assignment: list[int] | None = None
    total_similarity: int | None = None
    min_article_count_sum: int | None = None
    max_article_count_sum: int | None = None
    min_assignment: list[int] | None = None
    max_assignment: list[int] | None = None
    sim_matrix: list[list[int]] | None = None


def _assign(cost: np.ndarray, n_new: int, n_old: int) -> tuple[list[int], np.ndarray]:
    """匈牙利算法求最小权指派，返回 new->old 映射与所用边索引。"""
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = [-1] * n_new
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        mapping[r] = c
    return mapping, col_ind


def solve(
    new_weights: list[list[int]],
    old_weights: list[list[int]],
    new_article_counts: list[int],
    threshold: int,
    locks: list[tuple[int, int]],
    sum_old_indices: list[int],
) -> AssignmentResult:
    """完整求解：可行性 -> 最大相似度 -> 最优解下专题总篇数上下界。

    sum_old_indices: 需要合计篇数的旧主题下标集合 S。
    """
    n_new = len(new_weights)
    n_old = len(old_weights)
    sim = similarity_matrix(new_weights, old_weights)
    allowed = _allowed_edges(sim, threshold, locks, n_new, n_old)

    if not _has_perfect_matching(allowed):
        # 区分一下拒绝原因，便于改锁提示。
        bad_locks = [(ni, oi) for ni, oi in locks if sim[ni, oi] < threshold]
        if bad_locks:
            reason = "存在相似度低于下限的锁定边，无法组成含全部锁定的完整配对"
        elif locks:
            reason = "锁定关系与相似度下限共同限制下不存在完整一对一配对，请调整锁定或下限"
        else:
            reason = "相似度下限过高，不存在满足条件的完整一对一配对"
        return AssignmentResult(feasible=False, reason=reason, sim_matrix=sim.tolist())

    counts = np.asarray(new_article_counts, dtype=np.int64)
    # secondary[i, j] = 新主题 i 的篇数，当且仅当旧主题 j 在合计集合 S 中；
    # 即配对 (i -> j) 对“专题总篇数”的贡献。注意必须把篇数沿“列方向”
    # 广播：当两条边相似度相同时，匈牙利要靠不同新主题的篇数差异打破平局。
    old_mask = np.zeros(n_old, dtype=np.int64)
    old_mask[list(sum_old_indices)] = 1
    secondary = np.repeat(counts[:, None], n_old, axis=1) * old_mask[None, :]

    # 不可用边统一 INF；可用边按词典序拼代价。
    base = -LEX_K * sim.astype(np.int64)
    cost_min = np.where(allowed, base + secondary, INF)
    cost_max = np.where(allowed, base - secondary, INF)

    min_map, _ = _assign(cost_min, n_new, n_old)
    max_map, _ = _assign(cost_max, n_new, n_old)

    def _total_similarity(mapping: list[int]) -> int:
        return int(sum(sim[i, mapping[i]] for i in range(n_new)))

    def _count_sum(mapping: list[int]) -> int:
        return int(
            sum(
                new_article_counts[i]
                for i in range(n_new)
                if mapping[i] in set(sum_old_indices)
            )
        )

    # 两个解的总相似度必须一致（都等于最优值），做一次防御性校验。
    sim_min = _total_similarity(min_map)
    sim_max = _total_similarity(max_map)
    if sim_min != sim_max:  # pragma: no cover - 理论上不可能
        raise RuntimeError("词典序指派结果异常：两次求解的最优相似度不一致")

    cnt_min = _count_sum(min_map)
    cnt_max = _count_sum(max_map)
    if cnt_min > cnt_max:  # pragma: no cover - 理论上不可能
        raise RuntimeError("篇数下界大于上界，求解异常")

    return AssignmentResult(
        feasible=True,
        reason=None,
        assignment=min_map,
        total_similarity=sim_min,
        min_article_count_sum=cnt_min,
        max_article_count_sum=cnt_max,
        min_assignment=min_map,
        max_assignment=max_map,
        sim_matrix=sim.tolist(),
    )
