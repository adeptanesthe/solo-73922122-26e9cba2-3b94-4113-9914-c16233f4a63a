"""FastAPI 应用：报刊新旧主题模型核定单。

接口：
  POST /orders                      建单（无完整配对则 422 拒绝，不落库）
  GET  /orders                      查单列表
  GET  /orders/{order_id}           查单详情（锁定与统计始终可查）
  GET  /orders/{order_id}/locks     查当前锁定
  PUT  /orders/{order_id}/locks     整批替换锁定（不可行则 409 拒绝，原数据不变）
  GET  /examples                    /docs 可直接参考的请求示例

停用词试算（本轮新增）：
  PUT  /orders/{order_id}/samples       整批替换至多 60 篇样稿（换批即作废旧试算与已采用词表）
  GET  /orders/{order_id}/samples       查当前批次样稿
  POST /orders/{order_id}/stopword-trials        对当前批次跑一次试算
  GET  /orders/{order_id}/stopword-trials        查试算列表（含是否仍可被采用）
  GET  /orders/{order_id}/stopword-trials/{tid}  查试算详情
  POST /orders/{order_id}/stopword-trials/{tid}/adopt  采用一个有解试算
  GET  /orders/{order_id}/adopted-wordlist       分栏程序查询当前已采用词表（未采用 409）
"""

from __future__ import annotations

from typing import Any

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import RedirectResponse

from .models import (
    EXAMPLE_CREATE_PAYLOAD,
    EXAMPLE_INFEASIBLE_PAYLOAD,
    EXAMPLE_LOCK_REPLACE,
    EXAMPLE_TRIAL_ORDER_PAYLOAD,
    EXAMPLE_TRIAL_SAMPLES,
    WEIGHT_SUM,
    LockReplaceRequest,
    OrderCreate,
    StopwordTrialRequest,
)
from . import solver, storage, trial as stopwords


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init_db()
    yield


app = FastAPI(
    title="报刊专题篇数核定服务",
    description=(
        "录入新旧两版主题模型，在相似度下限与人工锁定约束下，求总相似度最高的"
        "一对一完整配对（匈牙利指派，不枚举排列），并给出所有最优配对下"
        "专题总篇数的上下界；上下界相同才给出可沿用旧口径的篇数。\n\n"
        "**停用词试算**：整批录入至多 60 篇样稿，每次圈出至多 18 个疑似干扰词，"
        "给出建议屏蔽词与每篇稿件试算前后的判定；编辑可采用有解试算，"
        "分栏程序查询当前批次已采用的词表。"
    ),
    version="1.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------- 业务编排

def _build_solution(payload: dict[str, Any], locks: list[dict[str, str]]) -> dict[str, Any]:
    """把 API 载荷翻译成求解器输入并组装响应。"""
    new_topics = payload["new_topics"]
    old_topics = payload["old_topics"]
    new_index = {t["id"]: i for i, t in enumerate(new_topics)}
    old_index = {t["id"]: i for i, t in enumerate(old_topics)}
    old_ids = [t["id"] for t in old_topics]
    new_ids = [t["id"] for t in new_topics]

    lock_pairs = [
        (new_index[lk["new_topic_id"]], old_index[lk["old_topic_id"]]) for lk in locks
    ]
    sum_old_indices = [old_index[oid] for oid in payload["old_topic_ids_to_sum"]]

    result = solver.solve(
        new_weights=[t["weights"] for t in new_topics],
        old_weights=[t["weights"] for t in old_topics],
        new_article_counts=[payload["new_article_counts"][tid] for tid in new_ids],
        threshold=payload["similarity_threshold"],
        locks=lock_pairs,
        sum_old_indices=sum_old_indices,
    )

    body: dict[str, Any] = {
        "feasible": result.feasible,
        "rejection_reason": result.reason,
        "similarity_matrix": result.sim_matrix,
        "similarity_matrix_axes": {"rows": new_ids, "columns": old_ids},
    }
    if not result.feasible:
        return body

    sum_old_set = set(payload["old_topic_ids_to_sum"])

    def _pairs(mapping: list[int]) -> list[dict[str, Any]]:
        return [
            {
                "new_topic_id": new_ids[i],
                "old_topic_id": old_ids[j],
                "similarity": result.sim_matrix[i][j],
                "new_article_count": payload["new_article_counts"][new_ids[i]],
            }
            for i, j in enumerate(mapping)
        ]

    def _special_count(mapping: list[int]) -> int:
        return int(
            sum(
                payload["new_article_counts"][new_ids[i]]
                for i, j in enumerate(mapping)
                if old_ids[j] in sum_old_set
            )
        )

    min_pairs = _pairs(result.min_assignment)
    max_pairs = _pairs(result.max_assignment)
    lower = _special_count(result.min_assignment)
    upper = _special_count(result.max_assignment)

    # 与求解器返回的边界交叉核对，防止编排层与求解层口径漂移。
    assert lower == result.min_article_count_sum
    assert upper == result.max_article_count_sum

    body["optimal_solution"] = {
        "total_similarity": result.total_similarity,
        "locks_included": sorted(
            (lk["new_topic_id"], lk["old_topic_id"]) for lk in locks
        ),
        "article_count_bounds": {
            "old_topic_ids_to_sum": payload["old_topic_ids_to_sum"],
            "lower_bound": lower,
            "upper_bound": upper,
            "lower_bound_assignment": min_pairs,
            "upper_bound_assignment": max_pairs,
            "bounds_equal": lower == upper,
            "reusable_article_count": lower if lower == upper else None,
            "old_calibration_reusable": lower == upper,
        },
    }
    return body


def _locks_as_dicts(locks: list) -> list[dict[str, str]]:
    return [lk.model_dump() for lk in locks]


# ---------------------------------------------------------------- 路由

@app.post(
    "/orders",
    status_code=status.HTTP_201_CREATED,
    summary="建单：录入两版主题并求最优完整配对与篇数上下界",
)
def create_order(body: OrderCreate) -> dict[str, Any]:
    payload = body.model_dump()
    locks = _locks_as_dicts(body.locks)
    solution = _build_solution(payload, locks)
    if not solution["feasible"]:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "message": "建单被拒绝：不存在满足相似度下限且包含全部锁定的完整配对",
                "rejection_reason": solution["rejection_reason"],
                "similarity_matrix": solution["similarity_matrix"],
                "similarity_matrix_axes": solution["similarity_matrix_axes"],
            },
        )
    record = storage.insert_order(payload, locks, solution)
    return record


@app.get("/orders", summary="查单列表")
def list_orders() -> list[dict[str, Any]]:
    return storage.list_orders()


@app.get("/orders/{order_id}", summary="查单详情（含锁定与统计）")
def get_order(order_id: str) -> dict[str, Any]:
    record = storage.get_order(order_id)
    if record is None:
        raise HTTPException(status_code=404, detail="查无此单")
    return record


@app.get("/orders/{order_id}/locks", summary="查当前人工锁定")
def get_locks(order_id: str) -> dict[str, Any]:
    record = storage.get_order(order_id)
    if record is None:
        raise HTTPException(status_code=404, detail="查无此单")
    return {"order_id": order_id, "locks": record["locks"], "updated_at": record["updated_at"]}


@app.put(
    "/orders/{order_id}/locks",
    summary="整批替换人工锁定并重算（不可行则拒绝，原锁定与统计保留）",
)
def replace_locks(order_id: str, body: LockReplaceRequest) -> dict[str, Any]:
    record = storage.get_order(order_id)
    if record is None:
        raise HTTPException(status_code=404, detail="查无此单")

    payload = record["payload"]
    new_ids = {t["id"] for t in payload["new_topics"]}
    old_ids = {t["id"] for t in payload["old_topics"]}
    unknown = [lk.new_topic_id for lk in body.locks if lk.new_topic_id not in new_ids]
    unknown += [lk.old_topic_id for lk in body.locks if lk.old_topic_id not in old_ids]
    if unknown:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"锁定引用了不存在的主题 id: {unknown}",
        )

    new_locks = _locks_as_dicts(body.locks)
    solution = _build_solution(payload, new_locks)
    if not solution["feasible"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "改锁被拒绝：新锁定下不存在完整配对，原有锁定与统计保持不变",
                "rejection_reason": solution["rejection_reason"],
                "current_locks": record["locks"],
            },
        )

    updated = storage.replace_locks(order_id, new_locks, solution)
    return updated


@app.get("/examples", include_in_schema=False)
def examples() -> dict[str, Any]:
    return {
        "create_order_example": EXAMPLE_CREATE_PAYLOAD,
        "infeasible_create_example": EXAMPLE_INFEASIBLE_PAYLOAD,
        "replace_locks_example": EXAMPLE_LOCK_REPLACE,
        "trial_order_example": EXAMPLE_TRIAL_ORDER_PAYLOAD,
        "trial_samples_example": EXAMPLE_TRIAL_SAMPLES,
        "curl_walkthrough": [
            "curl -X POST localhost:8000/orders -H 'Content-Type: application/json' "
            "-d @<(请参考 create_order_example 的 JSON)",
            "curl localhost:8000/orders",
            "curl -X PUT localhost:8000/orders/{order_id}/locks -H 'Content-Type: "
            "application/json' -d '{\"locks\": []}'",
        ],
    }


# ---------------------------------------------------------------- 停用词试算

def _require_order(order_id: str) -> dict[str, Any]:
    record = storage.get_order(order_id)
    if record is None:
        raise HTTPException(status_code=404, detail="查无此单")
    return record


def _require_batch(order_id: str) -> dict[str, Any]:
    batch = storage.get_current_batch(order_id)
    if batch is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="尚未录入当前批次样稿，请先整批替换样稿后再试算",
        )
    return batch


def _vocabulary(record: dict[str, Any]) -> list[str]:
    return record["payload"]["vocabulary"]


def _validate_against_order(record: dict[str, Any], request: StopwordTrialRequest) -> None:
    vocab = _vocabulary(record)
    new_ids = {t["id"] for t in record["payload"]["new_topics"]}
    errors: list[str] = []
    for s in request.samples:
        if len(s.weights) != len(vocab):
            errors.append(
                f"样稿 {s.id} 的权重数 {len(s.weights)} 与单内词表长度 {len(vocab)} 不一致"
            )
        elif sum(s.weights) != WEIGHT_SUM:
            errors.append(f"样稿 {s.id} 的词权重合计必须为 {WEIGHT_SUM}")
        if s.verified_new_topic_id not in new_ids:
            errors.append(
                f"样稿 {s.id} 核实的主题 {s.verified_new_topic_id} 不是本单的新版主题"
            )
    if errors:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=errors
        )


def _determination_body(det) -> dict[str, Any]:
    return {
        "scores": det.scores,
        "top_score": det.top_score,
        "assigned_topic_index": det.assigned_topic,
        "tied_topics": det.tied_topics,
        "manual_review": det.manual_review,
    }


def _normalize_samples(request: StopwordTrialRequest) -> list[dict[str, Any]]:
    return [
        {
            "id": s.id,
            "weights": list(s.weights),
            "verified_new_topic_id": s.verified_new_topic_id,
            "must_correct": s.must_correct,
        }
        for s in request.samples
    ]


def _run_trial(record: dict[str, Any], batch: dict[str, Any]):
    """求解并组装完整试算响应（不落库）。"""
    vocab = _vocabulary(record)
    new_topics = record["payload"]["new_topics"]
    new_ids = [t["id"] for t in new_topics]
    topic_weights = [t["weights"] for t in new_topics]
    samples = batch["samples"]

    verified = [new_ids.index(s["verified_new_topic_id"]) for s in samples]
    must = [bool(s["must_correct"]) for s in samples]
    result = stopwords.solve_stopwords(
        sample_weights=[s["weights"] for s in samples],
        verified_topic_indices=verified,
        must_correct=must,
        topic_weights=topic_weights,
    )

    blocked_idx = result.blocked_indices
    per_sample: list[dict[str, Any]] = []
    for k, s in enumerate(samples):
        before = result.original_determinations[k]
        after_det = stopwords.determine(
            stopwords.score_sample(s["weights"], topic_weights, set(blocked_idx))
        )
        v_idx = verified[k]
        per_sample.append(
            {
                "id": s["id"],
                "verified_new_topic_id": s["verified_new_topic_id"],
                "must_correct": bool(s["must_correct"]),
                "before": _sample_verdict(before, v_idx, new_ids),
                "after": _sample_verdict(after_det, v_idx, new_ids),
            }
        )

    body: dict[str, Any] = {
        "order_id": record["id"],
        "batch_id": batch["id"],
        "batch_seq": batch["seq"],
        "sample_count": len(samples),
        "feasible": result.feasible,
        "reason_code": result.reason_code,
        "reason": result.reason,
        "max_blocked_terms": stopwords.MAX_BLOCKED_TERMS,
        "blocked_count": len(blocked_idx),
        "blocked_indices": blocked_idx,
        "blocked_terms": [vocab[i] for i in blocked_idx],
        "min_required_terms": result.min_required_terms,
        "candidate_terms": [vocab[i] for i in result.candidate_indices],
        "unfixable_samples": [
            {
                "sample_id": samples[u.sample_index]["id"],
                "competing_topic_ids": [
                    new_ids[j] for j in u.competitor_indices
                ],
            }
            for u in result.unfixable
        ],
        "samples": per_sample,
        "before_summary": _verdict_summary(per_sample, "before"),
        "after_summary": _verdict_summary(per_sample, "after"),
    }
    return body


def _sample_verdict(det, verified_idx: int, new_ids: list[str]) -> dict[str, Any]:
    body = _determination_body(det)
    body["assigned_topic_id"] = (
        None if det.assigned_topic is None else new_ids[det.assigned_topic]
    )
    body["tied_topic_ids"] = [new_ids[j] for j in det.tied_topics]
    body["correct"] = (not det.manual_review) and det.assigned_topic == verified_idx
    return body


def _verdict_summary(per_sample: list[dict[str, Any]], phase: str) -> dict[str, int]:
    correct = sum(1 for p in per_sample if p[phase]["correct"])
    manual = sum(1 for p in per_sample if p[phase]["manual_review"])
    return {
        "correct": correct,
        "incorrect": len(per_sample) - correct - manual,
        "manual_review": manual,
    }


@app.put(
    "/orders/{order_id}/samples",
    summary="整批替换至多 60 篇样稿（换批即作废旧试算与已采用词表）",
)
def replace_samples(order_id: str, body: StopwordTrialRequest) -> dict[str, Any]:
    record = _require_order(order_id)
    _validate_against_order(record, body)
    batch = storage.create_batch(order_id, _normalize_samples(body))
    return {
        "order_id": order_id,
        "batch": batch,
        "adopted_wordlist_cleared": True,
    }


@app.get("/orders/{order_id}/samples", summary="查当前批次样稿")
def get_samples(order_id: str) -> dict[str, Any]:
    _require_order(order_id)
    batch = storage.get_current_batch(order_id)
    if batch is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="尚未录入当前批次样稿"
        )
    return batch


@app.post(
    "/orders/{order_id}/stopword-trials",
    status_code=status.HTTP_201_CREATED,
    summary="对当前批次跑一次停用词试算（至多圈出 18 个疑似干扰词）",
)
def create_trial(
    order_id: str, body: StopwordTrialRequest | None = None
) -> dict[str, Any]:
    """请求体可省略；若带上样稿，则同一请求里先整批替换样稿再试算。"""
    record = _require_order(order_id)
    if body is not None and body.samples:
        _validate_against_order(record, body)
        batch = storage.create_batch(order_id, _normalize_samples(body))
    else:
        batch = _require_batch(order_id)

    result = _run_trial(record, batch)
    saved = storage.save_trial(
        order_id, batch["id"], result["feasible"], result
    )
    return _trial_response(saved, batch, False)


@app.get("/orders/{order_id}/stopword-trials", summary="查试算列表（含是否仍可被采用）")
def list_trials(order_id: str) -> list[dict[str, Any]]:
    _require_order(order_id)
    current = storage.get_current_batch(order_id)
    adopted = storage.get_adopted(order_id)
    return [
        _trial_response(t, current, adopted is not None and adopted["trial_id"] == t["id"])
        for t in storage.list_trials(order_id)
    ]


@app.get("/orders/{order_id}/stopword-trials/{trial_id}", summary="查试算详情")
def get_trial(order_id: str, trial_id: str) -> dict[str, Any]:
    _require_order(order_id)
    t = storage.get_trial(trial_id)
    if t is None or t["order_id"] != order_id:
        raise HTTPException(status_code=404, detail="查无此试算")
    current = storage.get_current_batch(order_id)
    adopted = storage.get_adopted(order_id)
    return _trial_response(t, current, adopted is not None and adopted["trial_id"] == trial_id)


@app.post(
    "/orders/{order_id}/stopword-trials/{trial_id}/adopt",
    summary="采用一个有解试算（仅当前批次、有解的试算可被采用）",
)
def adopt_trial(order_id: str, trial_id: str) -> dict[str, Any]:
    _require_order(order_id)
    t = storage.get_trial(trial_id)
    if t is None or t["order_id"] != order_id:
        raise HTTPException(status_code=404, detail="查无此试算")
    current = storage.get_current_batch(order_id)
    if current is None or t["batch_id"] != current["id"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "该试算已因换批失去采用资格（试算绑定其生成时的批次，"
                "即使后来换回相同样稿也需重新试算）"
            ),
        )
    if not t["feasible"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": "无解试算不能被采用", "reason": t["result"].get("reason")},
        )
    result = t["result"]
    adopted_record = storage.adopt_trial(
        order_id,
        t["batch_id"],
        trial_id,
        result["blocked_terms"],
    )
    return {
        "order_id": order_id,
        "batch_id": t["batch_id"],
        "adopted": adopted_record,
        "blocked_terms": result["blocked_terms"],
        "blocked_indices": result["blocked_indices"],
    }


@app.get(
    "/orders/{order_id}/adopted-wordlist",
    summary="分栏程序查询当前已采用的词表；尚未采用时返回 409（未就绪）",
)
def get_adopted_wordlist(order_id: str) -> dict[str, Any]:
    _require_order(order_id)
    adopted = storage.get_adopted(order_id)
    current = storage.get_current_batch(order_id)
    if adopted is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "词表未就绪：当前批次尚未采用任何有解试算",
                "ready": False,
                "batch_id": current["id"] if current else None,
            },
        )
    # 防御性校验：已采用词表必须仍绑定当前批次。
    if current is None or adopted["batch_id"] != current["id"]:  # pragma: no cover
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": "词表未就绪：已采用词表已随换批失效", "ready": False},
        )
    t = storage.get_trial(adopted["trial_id"])
    return {
        "order_id": order_id,
        "ready": True,
        "batch_id": adopted["batch_id"],
        "batch_seq": current["seq"],
        "trial_id": adopted["trial_id"],
        "blocked_terms": adopted["blocked_terms"],
        "blocked_indices": t["result"]["blocked_indices"] if t else None,
        "adopted_at": adopted["adopted_at"],
    }


def _trial_response(
    t: dict[str, Any], current_batch: dict[str, Any] | None, adopted: bool
) -> dict[str, Any]:
    result = t["result"]
    is_current = current_batch is not None and t["batch_id"] == current_batch["id"]
    return {
        "trial_id": t["id"],
        "order_id": t["order_id"],
        "batch_id": t["batch_id"],
        "created_at": t["created_at"],
        "batch_is_current": is_current,
        "adoptable": bool(is_current and t["feasible"]),
        "adopted": adopted,
        "result": result,
    }


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")
