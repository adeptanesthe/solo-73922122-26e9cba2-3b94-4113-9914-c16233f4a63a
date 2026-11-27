#!/usr/bin/env python3
"""端到端实测脚本：直接对运行中的 uvicorn 发 HTTP 请求，打印关键结果。"""
import json
import os
import urllib.error
import urllib.request

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")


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

# ------------------------------------------------------------------ 停用词试算
TRIAL_ORDER = {
    "vocabulary": ["赛事", "活动", "时政", "经济", "文化"],
    "new_topics": [
        {"id": "N1", "weights": [0, 0, 600, 300, 100]},
        {"id": "N2", "weights": [0, 0, 100, 700, 200]},
        {"id": "N3", "weights": [0, 0, 250, 250, 500]},
        {"id": "N4", "weights": [400, 400, 100, 50, 50]},
    ],
    "old_topics": [
        {"id": "O1", "weights": [0, 0, 650, 300, 50]},
        {"id": "O2", "weights": [0, 0, 150, 700, 150]},
        {"id": "O3", "weights": [0, 0, 200, 300, 500]},
        {"id": "O4", "weights": [450, 400, 100, 50, 0]},
    ],
    "new_article_counts": {"N1": 120, "N2": 80, "N3": 60, "N4": 40},
    "old_topic_ids_to_sum": ["O1", "O2"],
    "similarity_threshold": 500,
    "locks": [],
}
TRIAL_SAMPLES = [
    {"id": "S1", "weights": [200, 200, 300, 250, 50],
     "verified_new_topic_id": "N1", "must_correct": True},
    {"id": "S2", "weights": [0, 0, 100, 800, 100],
     "verified_new_topic_id": "N2", "must_correct": False},
    {"id": "S3", "weights": [200, 150, 250, 250, 150],
     "verified_new_topic_id": "N3", "must_correct": True},
    {"id": "S4", "weights": [0, 0, 150, 700, 150],
     "verified_new_topic_id": "N2", "must_correct": False},
    {"id": "S5", "weights": [400, 250, 100, 200, 50],
     "verified_new_topic_id": "N4", "must_correct": False},
]

print("\n=== 停用词试算 ===")
code, trial_order = call("POST", "/orders", TRIAL_ORDER, 201)
toid = trial_order["id"]

# 未采用前，分栏程序查到未就绪（409）
code, not_ready = call("GET", f"/orders/{toid}/adopted-wordlist", expect=409)
print("  分栏程序/未采用:", not_ready["detail"]["message"])

# 整批替换样稿
code, batch = call("PUT", f"/orders/{toid}/samples", {"samples": TRIAL_SAMPLES}, 200)
print("  新批次:", batch["batch"]["id"], "序号", batch["batch"]["seq"])

# 试算
code, trial = call("POST", f"/orders/{toid}/stopword-trials", expect=201)
res = trial["result"]
print("  有解:", res["feasible"], "| 建议屏蔽词:", res["blocked_terms"],
      "| 最少词数:", res["min_required_terms"])
for s in res["samples"]:
    b, a = s["before"], s["after"]
    print(f"    {s['id']}: 前 {b['assigned_topic_id']}"
          f"{'(人工)' if b['manual_review'] else ''} -> 后 {a['assigned_topic_id']}"
          f" | 核实 {s['verified_new_topic_id']} | 后判定正确 {a['correct']}")
print("  前后汇总:", res["before_summary"], "->", res["after_summary"])

# 采用
tid = trial["trial_id"]
code, adopted = call("POST", f"/orders/{toid}/stopword-trials/{tid}/adopt", expect=200)
print("  已采用屏蔽词:", adopted["blocked_terms"])

code, wordlist = call("GET", f"/orders/{toid}/adopted-wordlist", expect=200)
print("  分栏程序/已就绪:", wordlist["ready"], wordlist["blocked_terms"])

# 换批（样稿完全相同）-> 旧试算失去采用资格、已采用词表作废
code, batch2 = call("PUT", f"/orders/{toid}/samples", {"samples": TRIAL_SAMPLES}, 200)
print("  换批为新批次:", batch2["batch"]["id"] != trial["batch_id"])
code, stale = call("POST", f"/orders/{toid}/stopword-trials/{tid}/adopt", expect=409)
print("  旧试算采用:", stale["detail"][:34])
code, not_ready2 = call("GET", f"/orders/{toid}/adopted-wordlist", expect=409)
print("  分栏程序/换批后:", not_ready2["detail"]["message"])

# 重新试算并可采用
code, trial2 = call("POST", f"/orders/{toid}/stopword-trials", expect=201)
call("POST", f"/orders/{toid}/stopword-trials/{trial2['trial_id']}/adopt", expect=200)
print("  新批次重新试算并采用成功")

# 无解试算：需 19 个词，超过 18 上限
CAP_ORDER = {
    "vocabulary": [f"w{i}" for i in range(20)],
    "new_topics": [
        {"id": "N1", "weights": [49] * 19 + [69]},
        {"id": "N2", "weights": [50] * 18 + [51] + [49]},
    ],
    "old_topics": [
        {"id": "O1", "weights": [49] * 19 + [69]},
        {"id": "O2", "weights": [50] * 18 + [51] + [49]},
    ],
    "new_article_counts": {"N1": 10, "N2": 20},
    "old_topic_ids_to_sum": ["O1"],
    "similarity_threshold": 0,
    "locks": [],
}
CAP_SAMPLES = [{"id": "C1", "weights": [50] * 20,
                "verified_new_topic_id": "N1", "must_correct": True}]
code, cap_order = call("POST", "/orders", CAP_ORDER, 201)
code, cap_trial = call(
    "POST", f"/orders/{cap_order['id']}/stopword-trials",
    {"samples": CAP_SAMPLES}, 201,
)
cap = cap_trial["result"]
print("  无解试算:", cap["feasible"], "|", cap["reason_code"],
      "| 最少需要:", cap["min_required_terms"], "个词")
print("  说明:", cap["reason"])

print("全部端到端调用完成。")
