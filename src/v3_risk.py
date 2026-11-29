"""Риск v3 для private: на val сигнал «активность объявления» видел и все истории test (больше будущего, чем будет у test).
Моделируем ситуацию test: пул историй (а) val+test — как при подборе; (б) только val — будущее лишь внутри сплита, как у test;
(в) только прошлые ленты — худший случай. Веса v3 фиксированы."""
import json
import sys
from pathlib import Path
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import build_v3 as b  # noqa: E402  (пересчитает сигналы; сабмиты перезапишутся теми же весами)
from protocol import paired, split_masks  # noqa: E402

out = []
p = lambda *a: (out.append(" ".join(str(x) for x in a)), Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8"))  # noqa: E731
k = b.keys["val"]
fid, y, ts = k["feed_id"].to_numpy(), k["target"].to_numpy(), k["timestamp"].to_numpy()
w = json.loads((b.ROOT / "reports/v3_weights.json").read_text())["v3"]
c = k.select("feed_id", "item_id").join(b.meta["val"], on="feed_id", how="left", maintain_order="left")
pools = {
    "(а) истории val+test": b.H,
    "(б) только истории val": b.VAL.select("user_id", pl.col("timestamp").alias("ts_b"), "history__item_id").explode("history__item_id").rename({"history__item_id": "item_id"}).drop_nulls(),
}
for name, Hp in list(pools.items()) + [("(в) только прошлые ленты val", None)]:
    h = (pools["(б) только истории val"] if Hp is None else Hp).filter(pl.col("item_id").is_in(c["item_id"].unique().implode()))
    j = c.join(h, on="item_id").filter(pl.col("user_id") != pl.col("user_id_right"))
    if Hp is None:
        j = j.filter(pl.col("ts_b") <= pl.col("timestamp"))
    a = j.group_by("feed_id", "item_id").agg(pl.len().alias("n"))
    n = c.select("feed_id", "item_id").join(a, on=["feed_id", "item_id"], how="left", maintain_order="left").fill_null(0)["n"].to_numpy()
    V = dict(b.S["val"])
    V["transd"] = b.zf(k, np.log1p(n))
    s = b.score(V, w)
    for part in ("early", "late"):
        m = split_masks(ts)[part]
        pr = paired(fid, y, s, V["core"], ts, part=part)
        p(f"{name}: покрытие {part}={float((n[m] > 0).mean()):.3f}; v3 к v1 на {part}: {pr['diff']:+.5f} [{pr['ci95'][0]:+.5f}; {pr['ci95'][1]:+.5f}]")
