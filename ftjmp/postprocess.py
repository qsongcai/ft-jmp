"""后处理方法：逐表 Simplex、clip-only，以及交叠差异与效用指标。"""
import numpy as np


def simplex_unit(y):
    """投影到和为 1 的单纯形（Wang & Carreira-Perpinan 2013）。"""
    u = np.sort(y)[::-1]
    cssv = np.cumsum(u)
    idx = np.arange(1, len(u) + 1)
    cond = u + (1.0 - cssv) / idx > 0
    j = np.where(cond)[0].max()
    theta = (cssv[j] - 1.0) / (j + 1)
    return np.maximum(y - theta, 0.0)


def simplex_project(y, total):
    """投影到非负、总量为 total 的单纯形。"""
    base = simplex_unit(y.reshape(-1) / total)
    return (base * total).reshape(y.shape)


def clip_only(y):
    """逐单元截断，不重标定。"""
    return y.clip(min=0.0)


def apply_per_table(tables, fn):
    return {C: fn(a) for C, a in tables.items()}


def _sum_to(tab, cols, C, J):
    """对表 C 中不属于 J 的轴求和，得到 J 边际。"""
    axes = tuple(i for i, a in enumerate(sorted(C, key=lambda x: cols.index(x)))
                 if a not in J)
    if not axes:
        return tab
    return tab.sum(axis=axes)


def overlap_l1_values(tables, cols, max_order=2):
    """Return raw L1 differences on exact pairwise shared marginals.

    ``max_order=2`` reproduces the benchmark diagnostic over one- and
    two-way intersections.  ``max_order=None`` checks every exact pairwise
    intersection used by the release gate.  Coarser marginals implied by an
    exact intersection are not enumerated separately.
    """
    out = []
    keys = list(tables.keys())
    for i in range(len(keys)):
        for k in range(i + 1, len(keys)):
            C, Cp = keys[i], keys[k]
            J = C & Cp
            if not J or (max_order is not None and len(J) > max_order):
                continue
            m1 = _sum_to(tables[C], cols, C, J)
            m2 = _sum_to(tables[Cp], cols, Cp, J)
            out.append(float(np.abs(m1 - m2).sum()))
    return np.array(out)


def overlap_discrepancies(tables, cols, n):
    """Return benchmark overlap L1 discrepancies normalized by true n."""
    values = overlap_l1_values(tables, cols, max_order=2)
    if len(values) == 0:
        return values
    return values / n


def utility(tables, true, n):
    """Mean L1、Mean L2、Max L1（均按 n 归一化，跨表等权）。"""
    l1, l2, mx = [], [], []
    for C in tables:
        d = tables[C] - true[C]
        l1.append(np.abs(d).sum() / n)
        l2.append(np.sqrt((d ** 2).sum()) / n)
        mx.append(np.abs(d).sum() / n)
    return {
        "mean_l1": float(np.mean(l1)),
        "mean_l2": float(np.mean(l2)),
        "max_l1": float(np.max(mx)),
    }


def total_stats(tables):
    totals = np.array([a.sum() for a in tables.values()])
    return totals.min(), totals.max()
