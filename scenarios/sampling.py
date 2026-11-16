"""从逻辑场景采样具体场景。纯 Python + NumPy。

一、网格采样（grid）
    每个参数取 m 个等间距的值，所有组合都取：d 个参数就是 m^d 个具体场景。
    这里取的是"把范围分成 m 段后每段的中点"，而不是包含端点的 linspace：
    这样每个值代表一段区间，和下面覆盖率度量的分段方式一致。
    优点：规整、可解释、完全确定。缺点：维数灾难——6 个参数每个只取 3 个值就要 729 个场景；
    反过来，给定 100 个样本的预算，6 维网格每维只能取 2 个值（2^6 = 64），每个参数只测了两个水平。

二、拉丁超立方采样（Latin hypercube sampling, LHS）
    要 n 个样本时，把每个参数的范围都分成 n 段，每个参数在每一段里恰好放一个样本；
    不同参数之间的段随机配对（每个参数各自独立打乱段的顺序），段内的位置也随机。
    为什么样本少时覆盖得更均匀：
      * 每个参数单独看，n 个样本正好铺满 n 段（一维投影是"满的"），不会像纯随机采样那样
        扎堆在某一段、漏掉另一段；
      * 与网格相比，n 个样本在每一维上就有 n 个不同的水平（网格只有 n^(1/d) 个），
        样本数不必是某个数的 d 次方。
    代价：两两参数组合的覆盖不保证（随机配对可能让某些组合格子空着），
    这就是下面覆盖率度量里同时报告"两两组合覆盖"的原因。

三、覆盖率度量
    把每个参数的范围分成 k 段（类别参数按类别数分），
      单参数覆盖 = 有样本落入的段数 / k，
      两两覆盖   = 两个参数的 k×k 格子里有样本的格子数 / (k×k)。
    这是组合测试（pairwise testing）里常用的衡量方式：很多失效由两个因素的组合引起。

四、合理性过滤
    采样只管在参数空间里撒点，不懂物理。撒出来的组合交给逻辑场景的 check()：
    开出道路、触发条件一开始就成立之类的（error）一定丢弃；预测会相撞、演不完的（warning）
    在 strict=True（默认）时也丢弃。丢弃会破坏 LHS"每段恰好一个"的性质，所以覆盖率要对留下的样本重算。

种子：所有随机性来自 numpy.random.default_rng(seed)，同一个种子结果完全相同。
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .logical import LogicalScenario, ParamSpec, Site


# --------------------------------------------------------------------------
# 单位超立方 → 参数值
# --------------------------------------------------------------------------
def _from_unit(spec: ParamSpec, u: float):
    """[0, 1) 上的数映射成参数值：连续参数线性映射到 [low, high]，类别参数等分成 len(choices) 段。"""
    if spec.is_categorical:
        idx = min(int(u * len(spec.choices)), len(spec.choices) - 1)
        return spec.choices[idx]
    return spec.low + u * (spec.high - spec.low)


def latin_hypercube_unit(n: int, d: int, seed: int) -> np.ndarray:
    """n × d 的 LHS 样本，落在单位超立方 [0, 1)^d 里。

    第 j 列：perm_j 是 0..n-1 的随机排列（第 i 个样本落在第 perm_j[i] 段），
    再加上段内的均匀随机位置，除以 n。所以每一列的 n 个值恰好各占 [k/n, (k+1)/n) 中的一段。
    """
    if n <= 0:
        return np.zeros((0, d))
    rng = np.random.default_rng(seed)
    u = np.empty((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        u[:, j] = (perm + rng.uniform(size=n)) / n
    return u


def grid_levels(n: int, specs: Sequence[ParamSpec]) -> int:
    """给定样本预算 n，连续参数每维取多少个水平 m：m^(连续维数) × Π(类别数) ≤ n 的最大 m（至少 1）。"""
    n_cont = sum(not s.is_categorical for s in specs)
    n_cat_combos = math.prod(len(s.choices) for s in specs if s.is_categorical)
    if n_cont == 0:
        return 1
    m = 1
    while (m + 1) ** n_cont * n_cat_combos <= n:
        m += 1
    return m


def grid_sample(specs: Sequence[ParamSpec], levels: int) -> List[dict]:
    """网格采样：连续参数取 levels 段的中点，类别参数取全部类别，做笛卡尔积。顺序确定。"""
    axes = []
    for s in specs:
        if s.is_categorical:
            axes.append(list(s.choices))
        else:
            axes.append([_from_unit(s, (i + 0.5) / levels) for i in range(levels)])
    return [dict(zip([s.name for s in specs], combo)) for combo in itertools.product(*axes)]


def lhs_sample(specs: Sequence[ParamSpec], n: int, seed: int) -> List[dict]:
    """LHS 采样 n 个参数组合（未取整）。"""
    u = latin_hypercube_unit(n, len(specs), seed)
    return [{s.name: _from_unit(s, u[i, j]) for j, s in enumerate(specs)} for i in range(n)]


# --------------------------------------------------------------------------
# 覆盖率
# --------------------------------------------------------------------------
def bin_index(spec: ParamSpec, value, k: int) -> int:
    """value 落在第几段（0 起）。连续参数把 [low, high] 等分成 k 段，value = high 归到最后一段；
    类别参数的段就是类别下标。"""
    if spec.is_categorical:
        return spec.choices.index(value)
    if spec.high == spec.low:
        return 0
    i = int(math.floor((float(value) - spec.low) / (spec.high - spec.low) * k))
    return min(max(i, 0), k - 1)


def n_bins(spec: ParamSpec, k: int) -> int:
    return len(spec.choices) if spec.is_categorical else k


@dataclass
class Coverage:
    k: int
    n_samples: int
    per_param: Dict[str, float]                 # 参数名 → 被覆盖的段的比例
    pairwise: Dict[Tuple[str, str], float]      # (参数 a, 参数 b) → 被覆盖的格子比例

    @property
    def mean_per_param(self) -> float:
        return float(np.mean(list(self.per_param.values()))) if self.per_param else 0.0

    @property
    def mean_pairwise(self) -> float:
        return float(np.mean(list(self.pairwise.values()))) if self.pairwise else 0.0

    @property
    def min_pairwise(self) -> float:
        return float(min(self.pairwise.values())) if self.pairwise else 0.0


def coverage(samples: Sequence[dict], specs: Sequence[ParamSpec], k: int = 5) -> Coverage:
    """覆盖率：每个参数分 k 段（类别参数按类别数），统计单参数和两两组合的覆盖比例。"""
    bins = {s.name: [bin_index(s, smp[s.name], k) for smp in samples] for s in specs}
    per = {s.name: len(set(bins[s.name])) / n_bins(s, k) for s in specs}
    pair = {}
    for a, b in itertools.combinations(specs, 2):
        cells = set(zip(bins[a.name], bins[b.name]))
        pair[(a.name, b.name)] = len(cells) / (n_bins(a, k) * n_bins(b, k))
    return Coverage(k, len(samples), per, pair)


def format_coverage(cov: Coverage) -> str:
    lines = [f"覆盖率（每个参数分 {cov.k} 段，样本 {cov.n_samples} 个）：",
             f"  单参数平均 {cov.mean_per_param:.0%}；两两组合平均 {cov.mean_pairwise:.0%}，最低 {cov.min_pairwise:.0%}"]
    width = max((len(n) for n in cov.per_param), default=0)
    for name, frac in cov.per_param.items():
        lines.append(f"    {name:<{width}}  {frac:.0%}")
    if cov.pairwise:
        worst = sorted(cov.pairwise.items(), key=lambda kv: kv[1])[:3]
        lines.append("  覆盖最差的两两组合：" + "；".join(f"{a}×{b} {f:.0%}" for (a, b), f in worst))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 采样 + 合理性过滤
# --------------------------------------------------------------------------
@dataclass
class SamplingResult:
    logical: str
    method: str
    seed: int
    requested: int
    kept: List[dict] = field(default_factory=list)
    rejected: List[Tuple[dict, list]] = field(default_factory=list)   # (参数, Issue 列表)

    @property
    def rejected_by_code(self) -> Counter:
        """按问题代码统计丢弃原因（一个组合可能有多个问题，各计一次）。"""
        c = Counter()
        for _, issues in self.rejected:
            c.update({i.code for i in issues})
        return c

    def summary(self) -> str:
        total = len(self.kept) + len(self.rejected)
        reasons = "，".join(f"{code} {n}" for code, n in self.rejected_by_code.most_common()) or "无"
        return (f"{self.logical}：{self.method} 采样 {total} 个，保留 {len(self.kept)}，"
                f"丢弃 {len(self.rejected)}（原因：{reasons}）")


def sample_scenarios(logical: LogicalScenario, method: str, n: int, seed: int = 0,
                     site: Optional[Site] = None, network=None, strict: bool = True,
                     round_digits: Optional[int] = 3) -> SamplingResult:
    """从逻辑场景采样具体参数组合，并用 check() 过滤。

    method："grid"（n 是预算，实际个数是不超过 n 的网格大小）或 "lhs"（恰好 n 个）。
    round_digits：连续参数四舍五入到几位小数（默认 3：毫米、毫秒级），让 .json 和 .xosc 里写的数一致、好读。
    不参与采样的参数（sampled=False）取默认值。
    """
    specs = logical.sampled_params
    if method == "grid":
        raw = grid_sample(specs, grid_levels(n, specs))
    elif method == "lhs":
        raw = lhs_sample(specs, n, seed)
    else:
        raise ValueError(f"未知采样方法 {method!r}，可选 grid / lhs")
    result = SamplingResult(logical.name, method, seed, n)
    for smp in raw:
        if round_digits is not None:
            smp = {k: (round(v, round_digits) if isinstance(v, float) else v) for k, v in smp.items()}
        params = logical.complete(smp)
        issues = logical.check(params, site, network)
        bad = [i for i in issues if i.level == "error" or (strict and i.level == "warning")]
        if bad:
            result.rejected.append((params, bad))
        else:
            result.kept.append(params)
    return result
