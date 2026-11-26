"""FastAPI 应用：报刊新旧主题模型核定单。

接口：
  POST /orders                      建单（无完整配对则 422 拒绝，不落库）
  GET  /orders                      查单列表
  GET  /orders/{order_id}           查单详情（锁定与统计始终可查）
  GET  /orders/{order_id}/locks     查当前锁定
  PUT  /orders/{order_id}/locks     整批替换锁定（不可行则 409 拒绝，原数据不变）
  GET  /examples                    /docs 可直接参考的请求示例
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
    LockReplaceRequest,
    OrderCreate,
)
from . import solver, storage


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init_db()
    yield


app = FastAPI(
    title="报刊专题篇数核定服务",
    description=(
        "录入新旧两版主题模型，在相似度下限与人工锁定约束下，求总相似度最高的"
        "一对一完整配对（匈牙利指派，不枚举排列），并给出所有最优配对下"
        "专题总篇数的上下界；上下界相同才给出可沿用旧口径的篇数。"
    ),
    version="1.0.0",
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
        "curl_walkthrough": [
            "curl -X POST localhost:8000/orders -H 'Content-Type: application/json' "
            "-d @<(请参考 create_order_example 的 JSON)",
            "curl localhost:8000/orders",
            "curl -X PUT localhost:8000/orders/{order_id}/locks -H 'Content-Type: "
            "application/json' -d '{\"locks\": []}'",
        ],
    }


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")
