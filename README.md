# 报刊新旧主题模型专题篇数核定服务

报刊换了主题模型后，编辑需要核定本月专题篇数能否沿用旧口径。本服务用 FastAPI
建单，录入新旧两版主题与词权重，在**相似度下限**与**人工锁定**约束下，求总
相似度最高的一对一完整配对，并在所有最优配对中给出专题总篇数的上下界；
上下界相同才给出可沿用旧口径的篇数。

## 业务规则与口径

- 新旧两版各 **2～16 个**主题，数量相同；两版**共用同一词表**。
- 每个主题的词权重为**非负整数**，合计必须等于 **1000**。
- 新版每个主题填篇数（非负整数，全部主题篇数合计至多 **1,000,000**，每篇只计一次）。
- 指定**需要合计的旧主题集合**与**相似度下限**。
- 主题间相似度：逐词取两主题较小权重后求和（直方图交）
  `sim(i,j) = Σ_w min(weight_new[i,w], weight_old[j,w])`，取值 0～1000。
- 配对要求：一对一完整配对；每对相似度都 ≥ 下限；完整配对必须包含全部人工锁定。
- 求**总相似度最高**的配对；在全部最优配对里，求专题总篇数（映射到指定旧主题
  集合上的新版篇数合计）的**下界与上界**，两端各附一套完整配对。
- 上下界相同 → `old_calibration_reusable = true` 并给出 `reusable_article_count`；
  否则不可沿用。
- 锁定可**整批替换**（PUT 覆盖，传空数组即清空）。
- 无完整配对：建单返回 422 且不落库；改锁返回 409 且**原锁定与历史统计保持不变、仍可查**。

## 算法（不枚举排列）

实现见 `app/solver.py`，全程多项式复杂度，n ≤ 16 时毫秒级返回：

1. **相似度矩阵**：NumPy 广播计算直方图交，O(n²·W)。
2. **可用性与可行性**：边可用 ⇔ 相似度 ≥ 下限且不与锁定冲突；用 Kuhn 增广路
   判断二分图是否存在完整匹配，O(n³)。锁定边不达标或共同约束下无完整匹配即拒绝。
3. **最大总相似度配对**：对代价矩阵跑 `scipy.optimize.linear_sum_assignment`
   （匈牙利算法，O(n³)），不可用边取极大代价 `INF`。
4. **最优配对下的篇数上下界**：每个新主题在任意完整配对中恰好出现一次，所以
   “全部篇数和”是常数；真正随配对变化的是落入指定旧主题集合 S 的篇数合计
   `Σ_i count[i]·[P(i)∈S]`。用**词典序单矩阵指派**一次求解，无需枚举排列或最优解：
   - 求下界：`cost = -K·sim + secondary`
   - 求上界：`cost = -K·sim - secondary`
   - `secondary[i,j] = count[i]·(旧主题 j 是否在 S 中)`，`K = 1,000,001`
     （大于二次目标最大可能值），保证相似度每多 1 分压过任意篇数差异，
     因此先最大化相似度、再在最优解中优化篇数。

测试用暴力枚举排列（仅 n ≤ 4）作为参考实现，与求解器结果逐项比对（见 `tests/`）。

## 目录结构

```
app/
  main.py       FastAPI 路由与业务编排
  solver.py     相似度、可行性、匈牙利指派、词典序上下界
  models.py     Pydantic 校验与 /docs 示例
  storage.py    SQLite 持久化（拒绝改锁不覆盖原数据）
tests/
  test_solver.py  求解器单测（含暴力枚举对照、同分、锁定、n=16 性能）
  test_api.py     API 端到端测试（TestClient + 临时库）
  e2e_live.py     对运行中服务发真实 HTTP 请求的实测脚本
Dockerfile
docker-compose.yml
requirements.txt
```

## 用 Docker Compose 启动

```bash
docker compose up --build
# 打开交互文档（含可直接试用的示例）
#   http://localhost:8000/docs
# 根路径 / 会重定向到 /docs
```

SQLite 数据文件位于容器内 `/srv/data`，通过命名卷 `topic-data` 持久化。

本地（无 Docker）运行：

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
.venv/bin/python -m pytest tests/ -q          # 跑测试（e2e_live.py 需先起服务）
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/orders` | 建单；无完整配对返回 422，不落库 |
| GET | `/orders` | 查单列表 |
| GET | `/orders/{id}` | 查单详情（锁定与统计始终可查） |
| GET | `/orders/{id}/locks` | 查当前锁定 |
| PUT | `/orders/{id}/locks` | 整批替换锁定并重算；不可行返回 409，原数据不变 |
| GET | `/examples` | 取可在 /docs 直接使用的示例 JSON |

### curl 示例

```bash
# 建单（示例载荷见 GET /examples 的 create_order_example，/docs 中也内置）
curl -X POST localhost:8000/orders -H 'Content-Type: application/json' \
  -d '{"vocabulary":["时政","经济","文化"],"new_topics":[{"id":"N1","weights":[750,200,50]},{"id":"N2","weights":[120,750,130]},{"id":"N3","weights":[60,120,820]},{"id":"N4","weights":[350,450,200]}],"old_topics":[{"id":"O1","weights":[800,150,50]},{"id":"O2","weights":[100,800,100]},{"id":"O3","weights":[50,100,850]},{"id":"O4","weights":[400,400,200]}],"new_article_counts":{"N1":120,"N2":80,"N3":60,"N4":40},"old_topic_ids_to_sum":["O1","O2"],"similarity_threshold":600,"locks":[{"new_topic_id":"N3","old_topic_id":"O3"}]}'

# 整批替换锁定（清空）
curl -X PUT localhost:8000/orders/<order_id>/locks \
  -H 'Content-Type: application/json' -d '{"locks":[]}'
```

## 内置示例的手工核算（4×4）

相似度矩阵（行=新版 N1..N4，列=旧版 O1..O4）：

```
        O1   O2   O3   O4
N1     950  350  200  650
N2     320  950  280  650
N3     230  280  970  380
N4     550  650  350  950
```

阈值 600、锁定 N3→O3 时，唯一最优配对为 N1→O1、N2→O2、N3→O3、N4→O4，
总相似度 3820；合计旧主题 O1、O2 的篇数 = 120 + 80 = 200，上下界相同，可沿用。
阈值改成 980（最大边仅 970）则无可用边，建单被 422 拒绝。
