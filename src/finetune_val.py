"""Дообучение готового ранкера v2 на лентах val (случайный показ) по фолдам пользователей.

Для каждого фолда: стартуем с весов исходной модели, учимся на остальных фолдах val (только клики, без aux-головы),
предсказываем свой фолд (OOF) и весь test. Test — среднее по фолдам и сидам.

    python -I src/finetune_val.py --run r2_full_s0 --name r2_full_s0_ft --folds 5 --seeds 3 --epochs 4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).parent))
from nn_data import load  # noqa: E402
from protocol import report as proto_report, split_masks  # noqa: E402
from ranker2 import RUNS, Muon, Ranker2, Store, keys, listwise, make_batches, predict, prefetch, split_params  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "competition"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--val", default="val_h256")
    ap.add_argument("--test", default="test_h256")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr-adam", type=float, default=2e-4)
    ap.add_argument("--lr-muon", type=float, default=0.004)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--tokens", type=int, default=6000)
    ap.add_argument("--ckpt", default="model.pt", help="файл чекпойнта исходного прогона (например model_step58560.pt)")
    ap.add_argument("--time-check", action="store_true",
                    help="train only on val-early and write validation predictions only for val-late")
    a = ap.parse_args()
    from reeval import run_args
    src = run_args(a.run)  # report.json → args.json (остановленные прогоны) → стандартные аргументы
    dev = torch.device("cuda")
    amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    from runlog import snapshot
    snapshot(out, a)
    t0 = time.time()

    V = load(a.val, cx_file=src.get("cx_file"))
    kv = keys(V)
    use_cx = bool(src.get("cx", False))
    vstore = Store(V, torch.device("cpu"), src["hist"], use_cx)
    n_cx = int(vstore.c_x.shape[1]) if vstore.c_x is not None else 0
    if not a.time_check:
        Te = load(a.test, cx_file=src.get("cx_file"))
        tstore = Store(Te, torch.device("cpu"), src["hist"], use_cx)
    # фолды по пользователям (user_id берём из исходных parquet val)
    u = pl.read_parquet(sorted((DATA / "val" / "impressions").glob("*.parquet")), columns=["feed_id", "user_id"])
    umap = dict(zip(u["feed_id"].to_list(), u["user_id"].to_list()))
    uid = np.array([umap[f] for f in V["feed_id"]], dtype=np.int64)
    fold = np.where(uid > 0, (uid * 2654435761) % (2 ** 32), (V["feed_id"].astype(np.int64) * 40503) % (2 ** 32)) % a.folds

    oof = np.zeros(len(kv), np.float64)
    test_acc = None if a.time_check else np.zeros(int(tstore.c_len_np.sum()), np.float64)
    early = split_masks(V["ts"])["early"]
    for seed in range(a.seeds):
        for k in range(1 if a.time_check else a.folds):
            torch.manual_seed(1000 * seed + k)
            model = Ranker2(src["d"], src["heads"], src["blocks"], src["hist_layers"], src["topk"], src["hist"], src["drop"],
                            dup=src.get("dup", False), n_cx=n_cx, pal=src.get("pal", False)).to(dev)
            model.load_state_dict(torch.load(RUNS / a.run / a.ckpt, weights_only=True))
            mu, ad = split_params(model)
            opt_m, opt_a = Muon(mu, lr=a.lr_muon), torch.optim.AdamW(ad, lr=a.lr_adam, weight_decay=0.01)
            scaler = torch.amp.GradScaler(enabled=amp == torch.float16)
            tr_idx = np.flatnonzero(early if a.time_check else fold != k)
            for ep in range(a.epochs):
                for _, b in prefetch(vstore, make_batches(vstore, tr_idx, a.batch, True, 100 * seed + 10 * k + ep, a.tokens), dev):
                    with torch.autocast("cuda", dtype=amp):
                        s, _ = model(b)
                    y = b["c_y"].float()
                    ny = y.sum(-1, keepdim=True)
                    keep = ny.squeeze(-1) > 0
                    loss = listwise(s, y / ny.clamp(min=1), b["c_mask"])[keep].mean()
                    opt_m.zero_grad(set_to_none=True)
                    opt_a.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    if scaler.is_enabled():
                        scaler.unscale_(opt_a)
                        inv = 1.0 / scaler.get_scale()
                        for p in mu:
                            if p.grad is not None:
                                p.grad.mul_(inv)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if scaler.is_enabled():
                        if all(torch.isfinite(p.grad).all() for p in mu if p.grad is not None):
                            opt_m.step()
                        scaler.step(opt_a)
                        scaler.update()
                    else:
                        opt_m.step()
                        opt_a.step()
            pv = predict(model, vstore, dev, amp, a.batch, a.tokens)
            m = np.repeat(~early if a.time_check else fold == k, vstore.c_len_np)
            oof[m] += pv[m] / a.seeds
            if not a.time_check:
                test_acc += predict(model, tstore, dev, amp, a.batch, a.tokens) / (a.folds * a.seeds)
            print(f"seed {seed} fold {k} done, {(time.time() - t0) / 60:.1f} min", flush=True)
    if a.time_check:
        from metric import all_ndcg
        kv = kv.filter(pl.Series(m))
        oof = oof[m]
        rep = all_ndcg(kv["feed_id"].to_numpy(), kv["target"].to_numpy(), oof)
    else:
        rep = proto_report(kv["feed_id"].to_numpy(), kv["target"].to_numpy(), oof, kv["ts"].to_numpy())
        keys(Te).select("feed_id", "item_id").with_columns(pred=pl.Series(test_acc)).write_parquet(out / "test_pred.parquet")
    kv.select("feed_id", "item_id").with_columns(pred=pl.Series(oof)).write_parquet(out / "val_pred.parquet")
    note = "trained on early, evaluated on late" if a.time_check else "val = OOF по фолдам пользователей"
    (out / "report.json").write_text(json.dumps({"args": vars(a), "source": a.run, "best": rep, "note": note},
                                                indent=2, ensure_ascii=False), encoding="utf-8")
    print("OOF", json.dumps(rep))


if __name__ == "__main__":
    main()
