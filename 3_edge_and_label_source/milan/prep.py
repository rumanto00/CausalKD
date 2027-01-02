"""Milan Telecom Italia (Big Data Challenge, ODbL 1.0, via CESNET TS-Zoo Zenodo 22721975): internet activity per 235 m square per 10 min,
summed over country codes; then 4x4 squares = one MEC site (25x25 sites)."""
import tables, numpy as np
f = tables.open_file("raw/TelecomItalia-telecommunications-service_provider-10_minutes.h5")
info = f.root.ts_ids_info.read(field="ts_id"), f.root.ts_ids_info.read(field="square_id"); sq = np.zeros(int(info[0].max()) + 1, np.int32) - 1; sq[info[0]] = info[1]
T = f.root.times.times_10_minutes.nrows; X = np.zeros((10001, T), np.float64); t = f.root.service_provider.agg_10_minutes; CH = 20_000_000
for s in range(0, t.nrows, CH):
    r = t.read(s, min(s + CH, t.nrows)); v = np.nan_to_num(r["internet_traffic"]); np.add.at(X, (sq[r["ts_id"]], r["id_time"]), v); print(s, flush=True)
X = X[1:10001] if sq.min() >= 1 and X[0].sum() == 0 else X[:10000]
g = X.reshape(100, 100, T); site = g.reshape(25, 4, 25, 4, T).sum((1, 3))           # square ids run row-major over the 100x100 grid
np.savez_compressed("milan_sites.npz", x=site.astype(np.float32), T=T); print("sites", site.shape, "zero share", float((site == 0).mean()), "min sq id", int(info[1].min()))
