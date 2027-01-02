"""CESNET-TimeSeries24 (Koumar et al. 2025, doi 10.1038/s41597-025-04603-x, CC BY 4.0): n_bytes per institution and 10-minute slot -> bytes.npz"""
import tarfile, numpy as np, pandas as pd
N = 40 * 7 * 144; ids, M, odd = [], [], []
with tarfile.open("raw/institutions.tar.gz") as t:
    for m in t:
        if "/agg_10_minutes/" in m.name and m.name.endswith(".csv"):
            d = pd.read_csv(t.extractfile(m), usecols=["id_time", "n_bytes"]); k = d.id_time.dtype.kind
            if k != "i": odd.append((m.name.split("/")[-1], len(d), str(d.id_time.dtype), int(d.id_time.isna().sum())))
            d = d.dropna(subset=["id_time"]); i = pd.to_numeric(d.id_time).to_numpy().astype("i8"); assert len(np.unique(i)) == len(i); x = np.full(N, np.nan); ok = i < N; x[i[ok]] = d.n_bytes.to_numpy(dtype="f8")[ok]
            ids.append(int(m.name.split("/")[-1][:-4])); M.append(x)
print("odd index files", odd[:10], len(odd))
o = np.argsort(ids); X = np.array(M)[o]; np.savez_compressed("bytes.npz", ids=np.array(ids)[o], x=X)
miss = np.isnan(X).mean(1); print("institutions", len(ids), "slots", N, "missing share quantiles", np.quantile(miss, [.1, .25, .5, .75, .9]).round(4), "below 2%:", (miss < .02).sum(), "below 5%:", (miss < .05).sum())
print("missing by week", np.isnan(X).reshape(len(ids), 40, -1).mean((0, 2)).round(3))
