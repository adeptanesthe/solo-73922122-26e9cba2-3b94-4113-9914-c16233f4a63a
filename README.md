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

## 停用词试算（新功能）

报头和固定署名会把稿件带到错误的栏目。编辑可以把一批样稿（至多 **60 篇**）
整批录入核定单，每篇填：按**单内词表**排列的非负整数词权重（合计 1000）、
核实的新版主题、以及是否属于**必须纠正**的稿件。每次试算圈出至多 **18 个**
疑似干扰词，给出建议屏蔽词与每篇稿件在试算前后的判定。

### 口径

- **打分**：样稿与新版主题逐词取较小权重求和；
- **试算（after）跳过屏蔽词**，**原判定（before）永远用全词表**；
- 最高分**并列** → `manual_review = true`，交人工，不算归对；
- 约束（样稿都需唯一归到核实主题）：
  - 所有 `must_correct = true` 的稿件必须归对；
  - 原先（全词表）就分对的稿件，屏蔽后**仍须分对**；
- 目标：**屏蔽词数最少**；同词数时按词表顺序做字典序取舍——在第一个取舍
  不同的位置，**优先屏蔽词表更靠前的词**（即 0/1 位向量按词表序取最大）；
- 单次至多 18 个词；最少词数超过 18 即视为**无解**并说明还差多少；
- 返回建议屏蔽的词（`blocked_terms`）与每篇稿件的 `before` / `after` 判定；
- **编辑只能采用有解的试算**；
- **换批使旧试算失去采用资格**：每次整批替换样稿都会生成新批次，即使改动后
  又换回完全相同的样稿，也必须重新试算；
- 分栏程序只能查到**当前批次已采用**的词表；尚未采用（或已随换批失效）时提示
  **未就绪**（HTTP 409）。

### 求解思路（精确且多项式外挂 MILP）

对样稿 s、核实主题 v 与任一竞争主题 t，令
`d_w = min(s_w, v_w) - min(s_w, t_w)`、`D = Σ_w d_w`。屏蔽集合 B 后该稿与 t 的
分差为 `D - Σ_{w∈B} d_w`，“唯一归对”等价于对每个 t≠v 都有
`Σ_{w∈B} d_w ≤ D - 1`。于是问题化为 0-1 整数线性规划：最小化 `Σ x_w`，
约束如上、外加 `Σ x_w ≤ 18`，用 `scipy.optimize.milp`（HiGHS）精确求解。
只有“至少在一条约束下 `d_w < 0`”的词才可能是最小解的一部分，据此过滤候选词。
字典序取舍先求最小词数 k，再在 `Σ x = k` 下按词表序取字典序最大的解
（候选 ≤ 24 时用 2 的幂目标一次求解，更多时分块处理）。

测试用暴力枚举全部词子集作参考实现（`tests/test_trial.py`），与求解器逐项比对。

## 目录结构

```
app/
  main.py       FastAPI 路由与业务编排
  solver.py     相似度、可行性、匈牙利指派、词典序上下界
  trial.py      停用词试算：打分、判定、最小屏蔽词（0-1 MILP）、字典序取舍
  models.py     Pydantic 校验与 /docs 示例
  storage.py    SQLite 持久化（拒绝改锁不覆盖原数据；批次/试算/已采用词表）
tests/
  test_solver.py    求解器单测（含暴力枚举对照、同分、锁定、n=16 性能）
  test_api.py       API 端到端测试（TestClient + 临时库）
  test_trial.py     试算求解器单测（暴力枚举对照、字典序、无解、18 词上限）
  test_trial_api.py 试算 API 测试（换批失效、采用、未就绪、无解）
  e2e_live.py       对运行中服务发真实 HTTP 请求的实测脚本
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

### 在 /docs 演示试算、采用与样稿更正

1. `POST /orders` 用 `GET /examples` 的 `trial_order_example`（或 /docs 示例下拉里的同名
   示例）建单，记下返回的 `id`。
2. `PUT /orders/{id}/samples` 用 `trial_samples_example` 整批录入 5 篇样稿。
3. `POST /orders/{id}/stopword-trials`（无请求体）试算：返回
   `blocked_terms=["赛事"]`，以及每篇的 `before`/`after` 判定——
   S1 原判定在 N1/N4 同分交人工，屏蔽后唯一归 N1；原先分对的 S2/S4 仍分对。
4. `POST /orders/{id}/stopword-trials/{trial_id}/adopt` 采用；随后
   `GET /orders/{id}/adopted-wordlist` 即可查到已采用词表（分栏程序视角）。
5. 再次 `PUT /orders/{id}/samples` 换批（哪怕样稿完全相同）：旧试算立即失去
   采用资格（adopt 返回 409），已采用词表作废，`adopted-wordlist` 回到未就绪（409）。
6. **样稿更正**：把 S1 改成 `[0,0,400,400,200]` 等已核准权重再试算，结果
   `blocked_terms=[]`、`min_required_terms=0`，即全词表下已全部判定正确，
   可直接采用空词表（见 `tests/test_trial_api.py::test_sample_correction_needs_no_blocked_terms`）。
7. 无解场景见 `tests/e2e_live.py` 末段：20 词示例需屏蔽 19 个词，
   超过 18 上限，返回 `feasible=false`、`reason_code=term_limit_exceeded` 与
   `min_required_terms=19`。

本地（无 Docker）运行：

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
.venv/bin/python -m pytest tests/ -q          # 跑测试（e2e_live.py 需先起服务）
BASE_URL=http://127.0.0.1:8000 .venv/bin/python tests/e2e_live.py   # 实测全流程
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/orders` | 建单；无完整配对返回 422，不落库 |
| GET | `/orders` | 查单列表 |
| GET | `/orders/{id}` | 查单详情（锁定与统计始终可查） |
| GET | `/orders/{id}/locks` | 查当前锁定 |
| PUT | `/orders/{id}/locks` | 整批替换锁定并重算；不可行返回 409，原数据不变 |
| PUT | `/orders/{id}/samples` | 整批替换至多 60 篇样稿；**换批即作废旧试算与已采用词表** |
| GET | `/orders/{id}/samples` | 查当前批次样稿 |
| POST | `/orders/{id}/stopword-trials` | 对当前批次试算；请求体可带 `samples` 先换批再试算 |
| GET | `/orders/{id}/stopword-trials` | 试算列表（含 `batch_is_current` / `adoptable`） |
| GET | `/orders/{id}/stopword-trials/{tid}` | 试算详情 |
| POST | `/orders/{id}/stopword-trials/{tid}/adopt` | 采用有解试算；非当前批次或不可行返回 409 |
| GET | `/orders/{id}/adopted-wordlist` | 分栏程序查已采用词表；未就绪返回 409 |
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

### 停用词试算 curl 示例

示例载荷见 `GET /examples` 的 `trial_order_example` 与 `trial_samples_example`
（/docs 中同样内置）。

```bash
# 1) 先用 trial_order_example 建单（5 词词表：赛事/活动/时政/经济/文化）
ORDER=$(curl -s -X POST localhost:8000/orders -H 'Content-Type: application/json' \
  -d @trial_order.json | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')

# 2) 未采用时，分栏程序查到未就绪（409）
curl -i localhost:8000/orders/$ORDER/adopted-wordlist

# 3) 整批替换样稿（至多 60 篇）
curl -X PUT localhost:8000/orders/$ORDER/samples -H 'Content-Type: application/json' \
  -d @trial_samples.json

# 4) 试算：返回建议屏蔽词与每篇 before/after 判定
TRIAL=$(curl -s -X POST localhost:8000/orders/$ORDER/stopword-trials \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["trial_id"])')

# 5) 采用有解试算；采用后分栏程序即可查到词表
curl -X POST localhost:8000/orders/$ORDER/stopword-trials/$TRIAL/adopt
curl localhost:8000/orders/$ORDER/adopted-wordlist

# 6) 换批（哪怕换回相同样稿）-> 旧试算失去采用资格、已采用词表作废
curl -X PUT localhost:8000/orders/$ORDER/samples -H 'Content-Type: application/json' \
  -d @trial_samples.json
curl -i localhost:8000/orders/$ORDER/adopted-wordlist      # 409 未就绪
curl -i -X POST localhost:8000/orders/$ORDER/stopword-trials/$TRIAL/adopt  # 409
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

## 内置示例的手工核算（停用词试算）

词表 `[赛事, 活动, 时政, 经济, 文化]`，新版主题：

| 主题 | 赛事 | 活动 | 时政 | 经济 | 文化 |
| --- | --- | --- | --- | --- | --- |
| N1 | 0 | 0 | 600 | 300 | 100 |
| N2 | 0 | 0 | 100 | 700 | 200 |
| N3 | 0 | 0 | 250 | 250 | 500 |
| N4 | 400 | 400 | 100 | 50 | 50 |

样稿 S1 权重 `[200,200,300,250,50]`，核实 N1，`must_correct=true`：

```
         N1   N2   N3   N4
全词表   600  400  550  600   -> N1、N4 同分，交人工（不算归对）
屏蔽赛事 600  400  550  400   -> 唯一归 N1（正确）
```

屏蔽“赛事”或“活动”都能让全部指定稿归对；两者词数相同，按字典序规则取词表
更靠前的**“赛事”**。试算结果：`blocked_terms=["赛事"]`，before 汇总
`correct=4, manual_review=1`，after 汇总 `correct=5`。
