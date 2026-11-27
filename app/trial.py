"""停用词（屏蔽词）试算核心求解模块。

业务口径
--------
* 每篇样稿与每个新版主题打分：逐词取较小权重求和（直方图交）。
* 试算时跳过被屏蔽的词；原判定（before）永远用全词表。
* 最高分并列 → 交人工（manual_review=True），不自动归入任何主题。
* “归对主题”要求：唯一最高分且等于该稿核实的新版主题（并列不算归对）。
* 必须纠正的稿件全部归对，且原先分对的稿件仍分对。
* 屏蔽词数最少；同词数时按词表顺序做字典序取舍：在第一个取舍不同的
  位置，优先选择“屏蔽该词”的那一组（即位向量按词表序取字典序最大）。
* 单次试算至多圈出 MAX_BLOCKED_TERMS = 18 个词；最少词数超过 18 视为无解。

求解思路（不枚举子集）
----------------------
对一首样稿 s、其核实主题 v 与任一竞争主题 t，令

    d_w = min(s_w, v_w) - min(s_w, t_w)
    D   = sum_w d_w

屏蔽集合 B 之后，该稿与竞争主题的分差为 D - sum_{w in B} d_w。
“唯一归对”等价于对每个 t != v 都有严格正分差（整数下即 >= 1）：

    sum_{w in B} d_w <= D - 1        （对每个 (s, t) 一条线性约束）

因此问题是一个 0-1 整数线性规划：最小化 sum x_w，约束如上，外加
sum x_w <= 18。scipy 的 HiGHS（scipy.optimize.milp）可精确求解。

候选词过滤：把某个约束的 d_w 变得更小（d_w < 0）才有帮助。若一个词在所有
约束下都 d_w >= 0，则从任何最小解里删掉它都不会破坏可行性，故任何最小
屏蔽集合都不会包含它。于是只需把“至少在一条约束下 d_w < 0”的词作为变量。

字典序取舍：先求最小词数 k；再在 sum x = k 下最大化按词表顺序的二进制定点
权重（越靠前的词权重越高）。候选词数 <= 24 时用 2 的幂作为单一目标一次
求解；更多时按每块 20 位分块处理，块内一次求解、逐块固定，结果与逐位贪心
等价（见 _lexicographic_select）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

# 单次试算最多圈出的疑似干扰词数。
MAX_BLOCKED_TERMS = 18
# 字典序快速路径的候选数上限：2**(n-1) 作为目标权重，n<=24 时目标量级
# 约 8.4e6，远小于 double 的整数精度 2**53；更多候选时分块处理。
_LEX_FAST_LIMIT = 24
# 分块字典序时每块的位置数；2**(20-1) 仍在精确范围内。
_LEX_BLOCK = 20
_MILP_TIME_LIMIT = 60.0


@dataclass
class Determination:
    """一首样稿在某个词表口径下的判定。"""

    scores: list[int]
    top_score: int
    assigned_topic: int | None
    tied_topics: list[int]
    manual_review: bool


@dataclass
class UnfixableSample:
    """即使屏蔽所有候选词也无法归对的样稿（诊断信息）。"""

    sample_index: int
    competitor_indices: list[int]


@dataclass
class StopwordSolution:
    feasible: bool
    reason_code: str | None
    reason: str | None
    blocked_indices: list[int] = field(default_factory=list)
    min_required_terms: int | None = None
    unfixable: list[UnfixableSample] = field(default_factory=list)
    candidate_indices: list[int] = field(default_factory=list)
    original_determinations: list[Determination] = field(default_factory=list)
    constrained_sample_indices: list[int] = field(default_factory=list)


def score_sample(
    sample_weights: list[int] | np.ndarray,
    topic_weights: list[list[int]] | np.ndarray,
    blocked_indices: set[int] | list[int] | None = None,
) -> np.ndarray:
    """直方图交打分；blocked_indices 中的词在双方都跳过。"""
    s = np.asarray(sample_weights, dtype=np.int64)
    t = np.asarray(topic_weights, dtype=np.int64)
    if blocked_indices:
        mask = np.ones(s.shape[0], dtype=bool)
        mask[list(blocked_indices)] = False
        s = s[mask]
        t = t[:, mask]
    return np.minimum(s[None, :], t).sum(axis=1)


def determine(scores: list[int] | np.ndarray) -> Determination:
    """取最高分；并列则交人工。"""
    values = [int(x) for x in scores]
    top = max(values)
    winners = [i for i, v in enumerate(values) if v == top]
    if len(winners) == 1:
        return Determination(values, top, winners[0], winners, False)
    return Determination(values, top, None, winners, True)


def _pair_data(
    samples: np.ndarray,
    topics: np.ndarray,
    verified: list[int],
    constrained: list[int],
) -> list[tuple[int, int, np.ndarray, int]]:
    """返回 (样稿下标, 竞争主题下标, d 向量, D) 列表。"""
    pairs: list[tuple[int, int, np.ndarray, int]] = []
    n_topics = topics.shape[0]
    for i in constrained:
        v = verified[i]
        v_scores = np.minimum(samples[i], topics[v])
        for t in range(n_topics):
            if t == v:
                continue
            d = v_scores - np.minimum(samples[i], topics[t])
            pairs.append((i, t, d, int(d.sum())))
    return pairs


def _constraints(
    pairs: list[tuple[int, int, np.ndarray, int]],
    candidates: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """把每对 (样稿, 竞争主题) 的约束写成稠密系数矩阵与上界。"""
    n_vars = len(candidates)
    rows = np.zeros((len(pairs), n_vars), dtype=np.float64)
    ubs = np.empty(len(pairs), dtype=np.float64)
    for r, (_, _, d, D) in enumerate(pairs):
        rows[r, :] = d[np.asarray(candidates, dtype=np.int64)]
        ubs[r] = D - 1
    return rows, ubs


@dataclass
class _MilpOutcome:
    """MILP 求解结果：状态区分“无解”与“超时未判定”。"""

    x: np.ndarray | None
    status: int  # scipy 状态码：0 最优，2 不可行，1 达时间上限，其余异常
    message: str


def _solve_milp(
    cost: np.ndarray,
    rows: np.ndarray,
    lbs: np.ndarray,
    ubs: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
) -> _MilpOutcome:
    """求解 0-1 规划并保留状态码，供上层区分无解与超时。"""
    n_vars = cost.shape[0]
    if n_vars == 0:
        # 无变量时没有选择余地；上层已在进入 MILP 前判定空集可行性。
        return _MilpOutcome(None, 2, "no_variables")
    res = milp(
        c=cost,
        constraints=LinearConstraint(csr_matrix(rows), lbs, ubs),
        integrality=np.ones(n_vars, dtype=np.uint8),
        bounds=Bounds(lower_bounds, upper_bounds),
        options={
            "disp": False,
            # 目标全为整数，相对间隙 0 即要求证明最优。
            "mip_rel_gap": 0.0,
            "time_limit": _MILP_TIME_LIMIT,
        },
    )
    if not res.success or res.x is None:
        return _MilpOutcome(None, int(res.status), str(res.message))
    return _MilpOutcome(np.rint(res.x).astype(np.int64), int(res.status), str(res.message))


def _satisfies(
    pairs: list[tuple[int, int, np.ndarray, int]],
    blocked: set[int],
) -> bool:
    for _, _, d, D in pairs:
        diff = D - int(sum(int(d[w]) for w in blocked))
        if diff < 1:
            return False
    return True


def _unfixable(
    samples: np.ndarray,
    topics: np.ndarray,
    verified: list[int],
    constrained: list[int],
) -> list[UnfixableSample]:
    """找出“连全部候选词都屏蔽”仍无法归对的样稿（真正的无解来源）。

    与求解器的候选词过滤保持一致：只把“至少在一条约束下 d_w < 0”的词视为
    可用；把这些词全部屏蔽后，若某竞争主题仍与核实主题同分或更高，则无论
    怎样取舍都无法让该稿唯一归对。
    """
    out: list[UnfixableSample] = []
    n_topics = topics.shape[0]
    for i in constrained:
        v = verified[i]
        v_scores = np.minimum(samples[i], topics[v])
        bad: list[int] = []
        for t in range(n_topics):
            if t == v:
                continue
            d = v_scores - np.minimum(samples[i], topics[t])
            remaining = int(d[d >= 0].sum())
            if remaining < 1:
                bad.append(t)
        if bad:
            out.append(UnfixableSample(sample_index=i, competitor_indices=bad))
    return out


def _lexicographic_select(
    rows: np.ndarray,
    ubs: np.ndarray,
    candidates: list[int],
    size: int,
) -> np.ndarray | None:
    """在 sum x = size 下按词表顺序取字典序最大的 0/1 向量。

    字典序 = 按词表顺序逐位比较，靠前的位置为 1 者优先。

    * 候选数 <= 24：用 2 的幂作单一目标，一次 MILP 完成（2^23 远小于
      double 的整数精度）。
    * 候选更多：分块处理，每块 <= 20 位，块内用 2 的幂作目标求出该块的
      字典序最大可扩展取值，再固定该块并处理下一块。块数有限，且每步都
      严格可行，结果与逐位贪心等价但求解次数少得多。
    """
    n_vars = len(candidates)
    if n_vars == 0:
        return np.zeros(0, dtype=np.int64)

    eq = np.ones((1, n_vars), dtype=np.float64)
    all_rows = np.vstack([rows, eq])
    lbs = np.concatenate([np.full(rows.shape[0], -np.inf), [float(size)]])
    ubs2 = np.concatenate([ubs, [float(size)]])

    if n_vars <= _LEX_FAST_LIMIT:
        powers = np.array(
            [2.0 ** (n_vars - 1 - p) for p in range(n_vars)], dtype=np.float64
        )
        out = _solve_milp(
            -powers, all_rows, lbs, ubs2, np.zeros(n_vars), np.ones(n_vars)
        )
        if out.x is not None and int(out.x.sum()) == size:
            blocked = {candidates[p] for p in range(n_vars) if out.x[p] == 1}
            if _satisfies_pairs(rows, ubs, candidates, blocked):
                return out.x
        # 数值异常时退回分块法。

    lower = np.zeros(n_vars)
    upper = np.ones(n_vars)
    x = np.zeros(n_vars, dtype=np.int64)
    for start in range(0, n_vars, _LEX_BLOCK):
        end = min(start + _LEX_BLOCK, n_vars)
        width = end - start
        if int(lower[start:end].sum()) == width:
            # 该块已被前序约束全部固定为 1。
            x[start:end] = 1
            continue
        cost = np.zeros(n_vars, dtype=np.float64)
        cost[start:end] = [-2.0 ** (width - 1 - (p - start)) for p in range(start, end)]
        out = _solve_milp(cost, all_rows, lbs, ubs2, lower, upper)
        if out.x is None:  # pragma: no cover - 理论上不会发生
            return None
        x[start:end] = out.x[start:end]
        lower[start:end] = out.x[start:end]
        upper[start:end] = out.x[start:end]

    if int(x.sum()) != size:  # pragma: no cover - 防御
        return None
    return x


def _satisfies_pairs(
    rows: np.ndarray,
    ubs: np.ndarray,
    candidates: list[int],
    blocked: set[int],
) -> bool:
    """用整数精确复核线性约束（防止浮点舍入误判）。"""
    pos = {w: p for p, w in enumerate(candidates)}
    for r in range(rows.shape[0]):
        lhs = int(sum(int(rows[r, pos[w]]) for w in blocked if w in pos))
        if lhs > int(round(ubs[r])):
            return False
    return True


def solve_stopwords(
    sample_weights: list[list[int]],
    verified_topic_indices: list[int],
    must_correct: list[bool],
    topic_weights: list[list[int]],
    max_terms: int = MAX_BLOCKED_TERMS,
) -> StopwordSolution:
    """求最小屏蔽词集合，使约束样稿都唯一归对、原先分对者仍分对。"""
    samples = np.asarray(sample_weights, dtype=np.int64)
    topics = np.asarray(topic_weights, dtype=np.int64)

    full_scores = np.minimum(
        samples[:, None, :], topics[None, :, :]
    ).sum(axis=2)
    originals = [determine(full_scores[i]) for i in range(samples.shape[0])]

    constrained = [
        i
        for i in range(samples.shape[0])
        if must_correct[i]
        or (not originals[i].manual_review and originals[i].assigned_topic == verified_topic_indices[i])
    ]

    if not constrained:
        return StopwordSolution(
            feasible=True,
            reason_code=None,
            reason=None,
            min_required_terms=0,
            original_determinations=originals,
            constrained_sample_indices=[],
        )

    pairs = _pair_data(samples, topics, verified_topic_indices, constrained)

    # 空集是否已经满足全部约束？
    if all(D >= 1 for _, _, _, D in pairs):
        return StopwordSolution(
            feasible=True,
            reason_code=None,
            reason=None,
            min_required_terms=0,
            original_determinations=originals,
            constrained_sample_indices=constrained,
        )

    candidate_set: set[int] = set()
    for _, _, d, _ in pairs:
        candidate_set.update(int(w) for w in np.nonzero(d < 0)[0])
    candidates = sorted(candidate_set)

    if not candidates:
        # 没有任何词能帮上忙，且空集不满足。
        return StopwordSolution(
            feasible=False,
            reason_code="no_feasible_blocklist",
            reason=(
                "无解：没有任何屏蔽词组合能让指定稿归对主题"
                "（干扰词的权重并不足以单独拉开分差）"
            ),
            min_required_terms=None,
            unfixable=_unfixable(samples, topics, verified_topic_indices, constrained),
            original_determinations=originals,
            constrained_sample_indices=constrained,
        )

    rows, ubs = _constraints(pairs, candidates)
    n_vars = len(candidates)

    # 第一轮：最少词数（带 18 上限）。
    cap_row = np.ones((1, n_vars), dtype=np.float64)
    rows_capped = np.vstack([rows, cap_row])
    lbs_capped = np.concatenate([np.full(rows.shape[0], -np.inf), [-np.inf]])
    ubs_capped = np.concatenate([ubs, [float(max_terms)]])
    capped = _solve_milp(
        np.ones(n_vars),
        rows_capped,
        lbs_capped,
        ubs_capped,
        np.zeros(n_vars),
        np.ones(n_vars),
    )

    if capped.x is None and capped.status == 1:
        # 达到时间上限，未证明无解：如实返回“超时”而非“无解”。
        return StopwordSolution(
            feasible=False,
            reason_code="solver_timeout",
            reason="试算超时：未能在时限内证明存在或不存在满足条件的屏蔽词组合",
            original_determinations=originals,
            constrained_sample_indices=constrained,
        )

    if capped.x is None:
        # 拆掉上限再求一次，区分“根本无解”与“超过 18 个词”。
        uncapped = _solve_milp(
            np.ones(n_vars),
            rows,
            np.full(rows.shape[0], -np.inf),
            ubs,
            np.zeros(n_vars),
            np.ones(n_vars),
        )
        if uncapped.status == 1:
            return StopwordSolution(
                feasible=False,
                reason_code="solver_timeout",
                reason="试算超时：未能在时限内证明存在或不存在满足条件的屏蔽词组合",
                original_determinations=originals,
                constrained_sample_indices=constrained,
            )
        if uncapped.x is None:
            bad = _unfixable(samples, topics, verified_topic_indices, constrained)
            if bad:
                reason = (
                    "无解：存在即使屏蔽所有干扰词也无法归对的稿件"
                    "（其核实主题与竞争主题的分数差距无法通过跳过词扭转）"
                )
            else:
                reason = (
                    "无解：各稿的纠偏需求互相冲突，找不到一组屏蔽词能同时满足"
                    "全部“指定稿归对、原先分对者仍分对”的约束"
                )
            return StopwordSolution(
                feasible=False,
                reason_code="no_feasible_blocklist",
                reason=reason,
                min_required_terms=None,
                unfixable=bad,
                candidate_indices=candidates,
                original_determinations=originals,
                constrained_sample_indices=constrained,
            )
        required = int(round(uncapped.x.sum()))
        return StopwordSolution(
            feasible=False,
            reason_code="term_limit_exceeded",
            reason=(
                f"无解：最少需屏蔽 {required} 个词，超过单次试算上限 {max_terms} 个"
            ),
            min_required_terms=required,
            candidate_indices=candidates,
            original_determinations=originals,
            constrained_sample_indices=constrained,
        )

    min_size = int(round(capped.x.sum()))

    x_lex = _lexicographic_select(rows, ubs, candidates, min_size)
    if x_lex is None:  # pragma: no cover - 防御
        return StopwordSolution(
            feasible=False,
            reason_code="solver_error",
            reason="试算求解失败：字典序取舍阶段未能得到可行解",
            original_determinations=originals,
            constrained_sample_indices=constrained,
        )

    blocked = sorted(candidates[p] for p in range(n_vars) if x_lex[p] == 1)
    if len(blocked) != min_size or not _satisfies(pairs, set(blocked)):  # pragma: no cover
        return StopwordSolution(
            feasible=False,
            reason_code="solver_error",
            reason="试算求解失败：结果未通过整数复核",
            original_determinations=originals,
            constrained_sample_indices=constrained,
        )

    return StopwordSolution(
        feasible=True,
        reason_code=None,
        reason=None,
        blocked_indices=blocked,
        min_required_terms=min_size,
        candidate_indices=candidates,
        original_determinations=originals,
        constrained_sample_indices=constrained,
    )
