"""请求/响应数据模型与输入校验。"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MIN_TOPICS = 2
MAX_TOPICS = 16
WEIGHT_SUM = 1000
MAX_TOTAL_ARTICLES = 1_000_000

# ---------------------------------------------------------------- /docs 示例
# 手工核算过的 4x4 示例，相似度矩阵见 README。
EXAMPLE_CREATE_PAYLOAD: dict = {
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

# 阈值高到不存在任何可用边，建单将被 422 拒绝。
EXAMPLE_INFEASIBLE_PAYLOAD = {
    **{k: v for k, v in EXAMPLE_CREATE_PAYLOAD.items() if k != "similarity_threshold"},
    "similarity_threshold": 980,
}

EXAMPLE_LOCK_REPLACE: dict = {"locks": []}

# 该锁定边相似度仅 200，低于阈值 600，改锁将被 409 拒绝且原数据保留。
EXAMPLE_CONFLICTING_LOCK_REPLACE: dict = {
    "locks": [{"new_topic_id": "N1", "old_topic_id": "O3"}]
}


class Topic(BaseModel):
    id: str = Field(..., min_length=1, description="主题唯一标识")
    weights: list[int] = Field(
        ...,
        description="按共用词表顺序排列的词权重；非负整数，合计必须等于 1000",
    )

    @field_validator("weights")
    @classmethod
    def _check_weights_non_negative(cls, v: list[int]) -> list[int]:
        if any(w < 0 for w in v):
            raise ValueError("词权重必须为非负整数")
        return v


class Lock(BaseModel):
    new_topic_id: str = Field(..., min_length=1)
    old_topic_id: str = Field(..., min_length=1)


MAX_BATCH_SAMPLES = 60
TRIAL_MAX_BLOCKED_TERMS = 18

# /docs 可直接试用的停用词试算示例。
# 需先建一张用 EXAMPLE_TRIAL_ORDER_PAYLOAD 创建的核定单，再把 EXAMPLE_TRIAL_SAMPLES
# 作为该单的样稿批次。两词“赛事”“活动”各自单独屏蔽都能让全部指定稿归对，
# 按“优先词表靠前”的取舍规则应选“赛事”；S1 原判定在 N1 与 N4 同分，交人工。
VOCAB_5 = ["赛事", "活动", "时政", "经济", "文化"]
EXAMPLE_TRIAL_ORDER_PAYLOAD: dict = {
    "vocabulary": VOCAB_5,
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

EXAMPLE_TRIAL_SAMPLES: list[dict] = [
    {"id": "S1", "weights": [200, 200, 300, 250, 50], "verified_new_topic_id": "N1",
     "must_correct": True},
    {"id": "S2", "weights": [0, 0, 100, 800, 100], "verified_new_topic_id": "N2",
     "must_correct": False},
    {"id": "S3", "weights": [200, 150, 250, 250, 150], "verified_new_topic_id": "N3",
     "must_correct": True},
    {"id": "S4", "weights": [0, 0, 150, 700, 150], "verified_new_topic_id": "N2",
     "must_correct": False},
    {"id": "S5", "weights": [400, 250, 100, 200, 50], "verified_new_topic_id": "N4",
     "must_correct": False},
]


class OrderCreate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                EXAMPLE_CREATE_PAYLOAD,
                EXAMPLE_INFEASIBLE_PAYLOAD,
                EXAMPLE_TRIAL_ORDER_PAYLOAD,
            ]
        }
    )

    vocabulary: list[str] = Field(..., min_length=1, description="两版共用词表")
    new_topics: list[Topic] = Field(..., description="新版主题，2～16 个")
    old_topics: list[Topic] = Field(..., description="旧版主题，数量与新版相同")
    new_article_counts: dict[str, int] = Field(
        ..., description="新版各主题篇数，键为新版主题 id，每篇只计一次"
    )
    old_topic_ids_to_sum: list[str] = Field(
        ..., min_length=1, description="需要合计篇数的旧主题 id 列表"
    )
    similarity_threshold: int = Field(..., ge=0, le=WEIGHT_SUM, description="相似度下限")
    locks: list[Lock] = Field(default_factory=list, description="人工锁定对应关系，可为空")

    @field_validator("vocabulary")
    @classmethod
    def _check_vocab_unique(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("共用词表中的词不能重复")
        return v

    @field_validator("new_article_counts")
    @classmethod
    def _check_counts_non_negative(cls, v: dict[str, int]) -> dict[str, int]:
        if any(c < 0 for c in v.values()):
            raise ValueError("篇数必须为非负整数")
        return v

    @model_validator(mode="after")
    def _check_all(self) -> "OrderCreate":
        vocab_size = len(self.vocabulary)
        n_new, n_old = len(self.new_topics), len(self.old_topics)

        if not (MIN_TOPICS <= n_new <= MAX_TOPICS):
            raise ValueError(f"新版主题数须在 {MIN_TOPICS}～{MAX_TOPICS} 之间")
        if n_new != n_old:
            raise ValueError("新旧两版主题数量必须相同")

        new_ids = [t.id for t in self.new_topics]
        old_ids = [t.id for t in self.old_topics]
        if len(set(new_ids)) != n_new:
            raise ValueError("新版主题 id 不能重复")
        if len(set(old_ids)) != n_old:
            raise ValueError("旧版主题 id 不能重复")

        for side, topics in (("新版", self.new_topics), ("旧版", self.old_topics)):
            for t in topics:
                if len(t.weights) != vocab_size:
                    raise ValueError(f"{side}主题 {t.id} 的权重数与词表长度不一致")
                if sum(t.weights) != WEIGHT_SUM:
                    raise ValueError(f"{side}主题 {t.id} 的词权重合计必须为 {WEIGHT_SUM}")

        if set(self.new_article_counts.keys()) != set(new_ids):
            raise ValueError("篇数必须且只能为每个新版主题各填一个")
        if sum(self.new_article_counts.values()) > MAX_TOTAL_ARTICLES:
            raise ValueError(f"篇数总数至多 {MAX_TOTAL_ARTICLES}")

        old_id_set = set(old_ids)
        unknown_sum = [x for x in self.old_topic_ids_to_sum if x not in old_id_set]
        if unknown_sum:
            raise ValueError(f"待合计旧主题 id 不存在: {unknown_sum}")
        if len(set(self.old_topic_ids_to_sum)) != len(self.old_topic_ids_to_sum):
            raise ValueError("待合计旧主题 id 不能重复")

        lock_new = [lk.new_topic_id for lk in self.locks]
        lock_old = [lk.old_topic_id for lk in self.locks]
        if len(set(lock_new)) != len(lock_new):
            raise ValueError("一个新版主题只能出现在一条锁定中")
        if len(set(lock_old)) != len(lock_old):
            raise ValueError("一个旧版主题只能出现在一条锁定中")
        unknown = [x for x in lock_new if x not in set(new_ids)] + [
            x for x in lock_old if x not in old_id_set
        ]
        if unknown:
            raise ValueError(f"锁定引用了不存在的主题 id: {unknown}")
        return self


class LockReplaceRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [EXAMPLE_LOCK_REPLACE, EXAMPLE_CONFLICTING_LOCK_REPLACE]
        }
    )

    locks: list[Lock] = Field(..., description="整批替换后的锁定关系（传空列表即清空）")

    @model_validator(mode="after")
    def _check_locks(self) -> "LockReplaceRequest":
        lock_new = [lk.new_topic_id for lk in self.locks]
        lock_old = [lk.old_topic_id for lk in self.locks]
        if len(set(lock_new)) != len(lock_new):
            raise ValueError("一个新版主题只能出现在一条锁定中")
        if len(set(lock_old)) != len(lock_old):
            raise ValueError("一个旧版主题只能出现在一条锁定中")
        return self


# ---------------------------------------------------------------- 停用词试算
class TrialSampleInput(BaseModel):
    id: str = Field(..., min_length=1, description="样稿唯一标识")
    weights: list[int] = Field(
        ...,
        description="按单内词表顺序排列的词权重；非负整数，合计必须等于 1000",
    )
    verified_new_topic_id: str = Field(..., min_length=1, description="核实后的新版主题 id")
    must_correct: bool = Field(
        default=False, description="是否属于必须纠正的稿件（true 时必须归对主题）"
    )

    @field_validator("weights")
    @classmethod
    def _check_non_negative(cls, v: list[int]) -> list[int]:
        if any(w < 0 for w in v):
            raise ValueError("词权重必须为非负整数")
        return v


class StopwordTrialRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"samples": EXAMPLE_TRIAL_SAMPLES}]}
    )

    samples: list[TrialSampleInput] = Field(
        ..., min_length=1, description=f"整批样稿（至多 {MAX_BATCH_SAMPLES} 篇）"
    )

    @model_validator(mode="after")
    def _check_samples(self) -> "StopwordTrialRequest":
        if len(self.samples) > MAX_BATCH_SAMPLES:
            raise ValueError(f"每批样稿至多 {MAX_BATCH_SAMPLES} 篇")
        ids = [s.id for s in self.samples]
        if len(set(ids)) != len(ids):
            raise ValueError("样稿 id 不能重复")
        return self

