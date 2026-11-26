#!/usr/bin/env python3
"""端到端实测脚本：直接对运行中的 uvicorn 发 HTTP 请求，打印关键结果。"""
import json
import urllib.request

BASE = "http://127.0.0.1:8000"


def call(method, path, body=None, expect=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            code, payload = resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        code, payload = e.code, json.loads(e.read())
    status = "OK" if expect is None or code == expect else "FAIL"
    print(f"[{status}] {method} {path} -> {code}")
    return code, payload


# 1) 正常建单（含锁定，唯一最优 => 上下界相同）
create = {
    "vocabulary": ["时政", "经济", "文化"],
    "new_topics": [
        {"id": "N1", "weights": [750, 200, 50]},
        {"id": "N2", "weights": [120, 750, 130]},
        {"id": "N3", "weights": [60, 120, 820]},
        {"id": "N4", "weights": [350, 450, 200]},
    ],
    "old_topics": [
        {"id": "O1", "weights": [800, 150, 50]},
        {"id": "O2", "weights": [100, 800, 100]},
        {"id": "O3", "weights": [50, 100, 850]},
        {"id": "O4", "weights": [400, 400, 200]},
    ],
    "new_article_counts": {"N1": 120, "N2": 80, "N3": 60, "N4": 40},
    "old_topic_ids_to_sum": ["O1", "O2"],
    "similarity_threshold": 600,
    "locks": [{"new_topic_id": "N3", "old_topic_id": "O3"}],
}
code, order = call("POST", "/orders", create, 201)
oid = order["id"]
sol = order["solution"]["optimal_solution"]
print("  总相似度:", sol["total_similarity"])
b = sol["article_count_bounds"]
print("  篇数上下界:", b["lower_bound"], "~", b["upper_bound"],
      "| 可沿用旧口径:", b["old_calibration_reusable"],
      "| 可沿用篇数:", b["reusable_article_count"])
print("  下界配对:", [(p["new_topic_id"], p["old_topic_id"]) for p in b["lower_bound_assignment"]])
print("  上界配对:", [(p["new_topic_id"], p["old_topic_id"]) for p in b["upper_bound_assignment"]])

# 2) 同分场景（2x2 全同权重 => 上下界不同，不可沿用）
tie = {
    "vocabulary": ["时政", "经济"],
    "new_topics": [{"id": "N1", "weights": [500, 500]}, {"id": "N2", "weights": [500, 500]}],
    "old_topics": [{"id": "O1", "weights": [500, 500]}, {"id": "O2", "weights": [500, 500]}],
    "new_article_counts": {"N1": 10, "N2": 90},
    "old_topic_ids_to_sum": ["O1"],
    "similarity_threshold": 0,
    "locks": [],
}
code, tie_order = call("POST", "/orders", tie, 201)
tb = tie_order["solution"]["optimal_solution"]["article_count_bounds"]
print("  同分场景上下界:", tb["lower_bound"], "~", tb["upper_bound"],
      "| 可沿用:", tb["old_calibration_reusable"])
print("  下界配对:", [(p["new_topic_id"], p["old_topic_id"]) for p in tb["lower_bound_assignment"]])
print("  上界配对:", [(p["new_topic_id"], p["old_topic_id"]) for p in tb["upper_bound_assignment"]])

# 3) 不可行建单被拒（422，不落库）
bad = dict(create, similarity_threshold=980)
n_before = len(call("GET", "/orders")[1])
code, rejected = call("POST", "/orders", bad, 422)
print("  拒绝原因:", rejected["detail"]["rejection_reason"])
n_after = len(call("GET", "/orders")[1])
print(f"  落库数量 {n_before} -> {n_after}（被拒单未入库）")

# 4) 整批替换锁定：清空
code, updated = call("PUT", f"/orders/{oid}/locks", {"locks": []}, 200)
print("  改锁后锁定:", updated["locks"])

# 5) 改锁为低于阈值的边 -> 409，原锁定与统计保留
code, conflict = call(
    "PUT", f"/orders/{oid}/locks",
    {"locks": [{"new_topic_id": "N1", "old_topic_id": "O3"}]}, 409,
)
print("  改锁被拒原因:", conflict["detail"]["rejection_reason"])
code, current = call("GET", f"/orders/{oid}")
print("  当前锁定（应为空，未被破坏）:", current["locks"])
print("  历史统计仍可查，总相似度:",
      current["solution"]["optimal_solution"]["total_similarity"])

# 6) 改回一条有效锁定并查询锁定接口
call("PUT", f"/orders/{oid}/locks",
     {"locks": [{"new_topic_id": "N2", "old_topic_id": "O2"}]}, 200)
code, locks_view = call("GET", f"/orders/{oid}/locks")
print("  锁定接口返回:", locks_view["locks"])

# 7) 输入校验：权重和不等于 1000
bad_weight = dict(create)
bad_weight["new_topics"] = [dict(t) for t in create["new_topics"]]
bad_weight["new_topics"][0] = {"id": "N1", "weights": [750, 200, 49]}
call("POST", "/orders", bad_weight, 422)

# 8) 404
call("GET", "/orders/ord_notexist", expect=404)
print("全部端到端调用完成。")
