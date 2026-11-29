"""NDCG на val для каждого признака по отдельности (лучший из знаков) + сверка метрики с CatBoost."""
import sys
from pathlib import Path
import numpy as np, polars as pl
sys.path.insert(0, str(Path(__file__).parent))
from metric import ndcg

d = pl.read_parquet(Path(__file__).resolve().parents[1] / "features/val/*.parquet")
f, y = d["feed_id"].to_numpy(), d["target"].to_numpy()
rows = []
for c in d.columns:
    if c in ("feed_id", "target", "item_id", "timestamp"):
        continue
    s = d[c].cast(pl.Float64).fill_nan(None).fill_null(-1e9).to_numpy()
    a, b = ndcg(f, y, s), ndcg(f, y, -s)
    rows.append((c, max(a, b), "+" if a >= b else "-"))
rows.sort(key=lambda r: -r[1])
out = [f"{c:>20} {v:.4f} {sg}" for c, v, sg in rows]
from catboost.utils import eval_metric
s = d["u_cos"].fill_nan(0).fill_null(0).to_numpy()
cb = eval_metric(y.tolist(), s.tolist(), "NDCG:type=Base", group_id=f.tolist())[0]
out.append(f"check u_cos: mine={ndcg(f, y, s):.6f} catboost={cb:.6f}")
Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")
