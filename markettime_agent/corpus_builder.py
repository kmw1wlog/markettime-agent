"""Build MarketTime-FinText-TimeSeries Corpus v1.0.

Prices are close-to-close. Day 0 is the last session on or before publication.
Outcome days 1..20 never enter input features. Each filing has an issuer window
and distinct contemporaneous sector peer windows, keyed by (event_id, ticker).
Only issuers are prediction examples. Graph snapshots are disjoint by cutoff.
"""

import argparse
from pathlib import Path
import json
import tempfile
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import run_cli, sha256, write_json

WINDOW = tuple(f"ret_day_{i:+d}" for i in range(-5, 21))
FEATURES = (
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "vol_5d",
    "vol_20d",
    "dd_20d",
    "vol_z20",
    "sector_rel_5d",
    "sector_rel_20d",
    "market_sync_20d",
)
TARGETS = ("post_vol_20d", "vol_regime_label", "event_impact_label", "abnormal_ret_5d")
SPLITS = ("train", "val", "test")
SECTORS = (
    "Energy",
    "Materials",
    "Industrials",
    "Consumer Discretionary",
    "Consumer Staples",
    "Health Care",
    "Financials",
    "Information Technology",
    "Communication Services",
    "Utilities",
    "Real Estate",
    "Unclassified",
)
ETFS = "XLE XLB XLI XLY XLP XLV XLF XLK XLC XLU XLRE".split()
RELATIONS = ("TICKER_IN_SECTOR", "SECTOR_IN_INDEX", "EVENT_ON_TICKER", "CO_REACTION_EDGE")
DISCLAIMER = "본 리포트는 시계열·이벤트 그래프 기반 해석용이며 투자자문·매매권유가 아닙니다."
CHAT_FILES = [f"markettime_sft_{s}.jsonl" for s in SPLITS] + ["markettime_eval_bench.jsonl"]
TABLES = ["multires_timeseries", "event_windows", "event_graph_edges", "commercetime_ops"]
DAY = np.timedelta64(1, "D")


def days(x):
    return np.asarray(x, dtype="datetime64[D]")


def split(x):
    return np.searchsorted(days(["2024-01-01", "2024-10-01"]), days(x), side="right")


def sector_ids(sic):
    # SIC division proxy, not a licensed GICS classification.
    prefix = pd.to_numeric(sic, errors="coerce").fillna(0).to_numpy(dtype=int)
    prefix = np.where(prefix >= 100, prefix // 100, prefix)
    groups = [
        [13, 29],
        [10, 12, 14, 24, 26, 28, 32, 33],
        [15, 16, 17, 34, 35, 37, 40, 41, 42, 44, 45, 46, 47, 50, 73, 87],
        [22, 23, 25, 30, 31, 39, 52, 53, 55, 56, 57, 58, 59, 70, 75, 78, 79],
        [1, 2, 7, 9, 20, 21, 51, 54],
        [38, 80],
        [60, 61, 62, 63, 64, 67],
        [36],
        [27, 48],
        [49],
        [65],
    ]
    return np.select([np.isin(prefix, g) for g in groups], range(11), 11).astype("int8")


def filings(root):
    sec = pd.read_parquet(root / "us-security.parquet", columns=["gvkey", "iid", "tic", "excntry"])
    sec = sec[sec.excntry.eq("USA")].dropna(subset=["tic"]).sort_values("iid")
    sec["ticker"] = sec.tic.str.upper().str.replace(r"\.\d+$", "", regex=True)
    f = pd.read_parquet(root / "us-secd-20261122/fundq.parquet", columns=["gvkey", "rdq", "datadate"])
    f = f.dropna().merge(sec.drop_duplicates("gvkey")[["gvkey", "ticker"]], on="gvkey")
    us = f.rename(columns={"rdq": "published_date", "datadate": "period_end"})
    us = us.assign(source="WRDS_FUNDQ", market="US", evidence=f.gvkey.astype(str))
    kr = pd.read_csv(root / "kr-filings.csv", dtype=str)
    kr["source"] = "OPENDART"
    eps = [pd.read_parquet(p) for p in sorted(root.glob("dart-quarterly-eps-*.parquet"))]
    if eps:
        kr = pd.concat([kr, pd.concat(eps).assign(source="OPENDART_EPS")], ignore_index=True)
    kr["ticker"] = kr.symbol.astype(str).str.zfill(6)
    kr["period_end"] = pd.to_datetime(kr.period_month, errors="coerce") + pd.offsets.MonthEnd(0)
    kr["published_date"] = pd.to_datetime(kr.published, errors="coerce")
    kr["market"] = "KR"
    cols = ["market", "ticker", "published_date", "period_end", "source", "evidence"]
    out = pd.concat([us[cols], kr[cols]], ignore_index=True)
    for k in cols[2:4]:
        out[k] = pd.to_datetime(out[k], errors="coerce")
    out = out.dropna(subset=cols[:4]).drop_duplicates(cols[:4], keep="last")
    out = out[out.period_end <= out.published_date].reset_index(drop=True)
    out["event_id"] = np.arange(len(out))
    return out


def company_names(root):
    n = pd.read_parquet(
        root / "us-company-names.parquet", columns=["permno", "namedt", "nameendt", "siccd", "ticker"]
    )
    n = n.dropna(subset=["namedt"]).sort_values(["permno", "namedt"])
    n["sector_id"] = sector_ids(n.siccd)
    return n


def date_key(ids, dates):
    return np.asarray(ids, dtype="int64") * 1_000_000 + days(dates).astype("int64")


def read_prices(files, market, names):
    if market == "US":
        p = pq.read_table(files, columns=["date", "permno", "ticker", "ret", "volume"]).to_pandas(
            date_as_object=False
        )
        p = p.dropna(subset=["date", "permno", "ticker"]).sort_values(["permno", "date"])
        p["ticker"] = p.ticker.str.upper()
        j = (
            np.searchsorted(
                date_key(names.permno, names.namedt), date_key(p.permno, p.date), side="right"
            )
            - 1
        )
        # An expired name cannot identify a new listing. Beyond the coverage
        # horizon retain the last known SIC only for an unchanged name.
        end = days(names.nameendt)[j]
        valid = (j >= 0) & (names.permno.to_numpy()[j] == p.permno.to_numpy())
        valid &= (
            (days(p.date) <= end)
            | np.isnat(end)
            | (
                (end == np.nanmax(days(names.nameendt)))
                & (p.ticker.to_numpy() == names.ticker.to_numpy()[j])
            )
        )
        p["sector_id"] = np.where(valid, names.sector_id.to_numpy()[j], 11)
    else:
        cols = pq.ParquetFile(files[0]).schema_arrow.names
        if "isin" in cols:
            p = pq.read_table(
                files, columns=["isin", "datadate", "prccd", "trfd", "ajexdi", "cshtrd"]
            ).to_pandas(date_as_object=False)
            p = p.rename(columns={"datadate": "date", "cshtrd": "volume"})
            p = p[p["isin"].str.startswith("KR7", na=False)].sort_values(["isin", "date"]).copy()
            p["ticker"] = p["isin"].str[3:9]
            price = p.prccd * p.trfd.fillna(1) / p.ajexdi.replace(0, np.nan)
            p["adjusted"] = price
            p["ret"] = price.groupby(p["isin"]).pct_change(fill_method=None)
        else:
            p = pd.read_parquet(files).rename(columns={"symbol": "ticker"})
            p["ticker"] = p.ticker.astype(str).str.zfill(6)
            p = p.sort_values(["ticker", "date"])
            if "ret" not in p:
                p["adjusted"] = p.price
                p["ret"] = p.groupby("ticker").price.pct_change(fill_method=None)
        p["permno"] = pd.factorize(p.ticker)[0]
        if "sector_id" not in p:
            p["sector_id"] = 11  # no historical SIC in the DART feed
    cols = ["date", "permno", "ticker", "ret", "volume", "sector_id"]
    if "adjusted" in p:
        cols.append("adjusted")
    return p[cols].drop_duplicates(["permno", "date"]).reset_index(drop=True)


def synthetic():
    rng = np.random.default_rng(263)
    d = pd.bdate_range("2023-01-02", "2025-05-31")
    frames, events = [], []
    for market in ("US", "KR"):
        for i in range(8):
            t = f"TC{i}" if market == "US" else f"{i + 1:06d}"
            r = rng.normal(0, 0.011 + 0.009 * (np.arange(len(d)) // 40 % 2), len(d))
            for j in range(60 + i * 3, len(d) - 20, 42):
                r[j + 1 : j + 6] *= rng.choice([0.3, 1, 3])
                events.append(
                    (len(events), market, t, d[j], d[j] - pd.Timedelta(days=30), "SYNTHETIC", str(j))
                )
            frames.append(
                pd.DataFrame(
                    dict(
                        date=d,
                        permno=i,
                        ticker=t,
                        ret=r,
                        sector_id=i // 4,
                        volume=rng.integers(100, 10000, len(d)),
                        market=market,
                    )
                )
            )
    return pd.concat(frames), pd.DataFrame(
        events,
        columns=["event_id", "market", "ticker", "published_date", "period_end", "source", "evidence"],
    )


def rolling_sum(x, n):
    s = np.cumsum(x, dtype=np.float64)
    return s - np.roll(s, n)


def std(x, n):
    return np.sqrt(np.maximum(0, rolling_sum(x * x, n) / n - (rolling_sum(x, n) / n) ** 2))


def features(p):
    """Segmented windows. Invalid prefixes and suffixes are masked before sampling."""
    ids = p.permno.to_numpy()
    d = days(p.date)
    raw = p.ret.to_numpy(dtype=float)
    valid = np.isfinite(raw) & (raw > -1)
    r = np.where(valid, raw, 0.0)
    v = np.nan_to_num(p.volume.to_numpy(dtype=float))
    log = np.log1p(r)

    def compounded(n):
        return np.expm1(np.clip(rolling_sum(log, n), -40, 40))

    r5, r20 = compounded(5), compounded(20)
    s20 = std(r, 20)
    history = (ids == np.roll(ids, 19)) & (rolling_sum(~valid, 20) == 0)
    history[:19] = False

    def average(x, groups, keep):
        count = np.bincount(groups, weights=keep)
        sums = np.bincount(groups, weights=x * keep)
        return (sums / np.maximum(count, 1))[groups]

    day = (d - d.min()).astype(int)
    sector = day * 12 + p.sector_id.to_numpy()
    m = average(r, day, valid)
    m5 = average(r5, day, history)
    sec5 = average(r5, sector, history)
    sec20 = average(r20, sector, history)
    sync = rolling_sum(r * m, 20) / 20 - rolling_sum(r, 20) * rolling_sum(m, 20) / 400
    sync /= np.maximum(s20 * std(m, 20), 1e-12)
    wealth = np.cumsum(log)
    drawdown = np.expm1(wealth - pd.Series(wealth).rolling(20, min_periods=1).max().to_numpy())
    z = (v - rolling_sum(v, 20) / 20) / np.maximum(std(v, 20), 1e-8)
    x = np.stack(
        [r, r5, r20, std(r, 5), s20, drawdown, z, r5 - sec5, r20 - sec20, sync.clip(-1, 1)], axis=1
    ).astype("float32")
    future = (ids == np.roll(ids, -20)) & np.roll(history, -20)
    future[-20:] = False
    ok = history & future & (split(d) == split(np.roll(d, -20)))
    seq = ok & (ids == np.roll(ids, 50)) & (rolling_sum(~history, 32) == 0)
    seq[:50] = False
    post = np.roll(s20, -20)
    ratio = post / np.maximum(s20, 1e-6)
    abnormal = np.roll(r5 - m5, -5)
    impact = np.select([np.abs(abnormal) >= 0.08, ratio >= 1.25], [2, 1], 0)
    y = np.stack([post, np.digitize(post, [0.012, 0.025]), impact, abnormal], axis=1).astype("float32")
    return x, y, ok, seq, sec5


def batches(root, fake, smoke):
    if fake:
        p, f = synthetic()
        for m in ("US", "KR"):
            yield m, p[p.market == m].reset_index(drop=True), f[f.market == m], None, 1
        return
    f, names = filings(root), company_names(root)
    for market, folder in [("US", "wrds-us-daily"), ("KR", "wrds-kr-daily")]:
        paths = sorted((root / folder).glob("*.parquet"))
        if market == "KR" and not paths:
            paths = sorted(root.glob("data-*/secd_*.parquet"))
        if not paths:
            raise FileNotFoundError(f"{market} prices required for real reactions under {root}")
        by_year = {}
        for path in paths:
            suffix = path.stem.split("_")[-1]
            if suffix.isnumeric() and len(suffix) == 4:
                by_year.setdefault(int(suffix), []).append(path)
        if sum(map(len, by_year.values())) != len(paths):
            by_year = {None: paths}
        if smoke and None not in by_year:
            by_year = {y: v for y, v in by_year.items() if 2023 <= y <= 2025}
        # One year of overlap on each side, trimmed to the actual context.
        prev = following = None
        for year in sorted(by_year):
            cur = following if following is not None else read_prices(by_year[year], market, names)
            if smoke:
                chosen = cur.ticker.drop_duplicates().iloc[:350]
                cur = cur[cur.ticker.isin(chosen)]
            if year is None:
                yield market, cur.reset_index(drop=True), f[f.market == market], None, 1
                continue
            nxt = following = None
            if year + 1 in by_year:
                nxt = following = read_prices(by_year[year + 1], market, names)
                nxt = nxt[days(nxt.date) < np.datetime64(f"{year + 1}-03-01")]
            parts = [cur, nxt, prev]
            key = "ticker" if market == "KR" else "permno"
            p = pd.concat(parts, ignore_index=True).sort_values([key, "date"], ignore_index=True)
            if market == "KR":
                p["permno"] = pd.factorize(p.ticker)[0]
                if "adjusted" in p:
                    p["ret"] = p.groupby("permno").adjusted.pct_change(fill_method=None)
            prev = cur[days(cur.date) >= np.datetime64(f"{year}-09-01")]
            ff = f[(f.market == market) & (f.published_date.dt.year == year)]
            yield market, p, ff, year, sum(y < 2024 for y in by_year)


def align(market, p, f, x, y, ok, sec5):
    d = days(p.date)
    tick = p.ticker.to_numpy()
    ids, names = pd.factorize(tick)
    keys = date_key(ids, d)
    order = keys.argsort()
    q = date_key(pd.Index(names).get_indexer(f.ticker), f.published_date)
    pos = np.searchsorted(keys[order], q, side="right") - 1
    a = order[pos]
    valid = (pos >= 0) & (q - keys[a] <= 5) & ok[a]
    valid &= split(f.published_date) == split(d[a])
    a = a[valid]
    f = f.iloc[np.flatnonzero(valid)].reset_index(drop=True)
    if not len(a):
        return None
    sector = p.sector_id.to_numpy(dtype=int)
    group = d.astype("int64") * 12 + sector
    # Rank by symbol, independent of the reaction. Peer outcomes are auxiliary
    # labels, never the peer features used in the graph or in prompts.
    pool = np.flatnonzero(ok & (sector != 11))
    pool = pool[np.lexsort((ids[pool], group[pool]))]
    start = np.searchsorted(group[pool], group[a])
    end = np.searchsorted(group[pool], group[a], side="right")
    rows, obs = [np.arange(len(a))], [a]
    for k in range(1, 7):
        if not len(pool):
            break
        j = start + (f.event_id.to_numpy() + k) % np.maximum(1, end - start)
        b = pool[j.clip(max=len(pool) - 1)]
        keep = (end - start >= k) & (ids[a] != ids[b])
        rows.append(np.flatnonzero(keep))
        obs.append(b[keep])
    idx, b = np.concatenate(rows), np.concatenate(obs)
    w = f.iloc[idx].reset_index(drop=True).rename(columns={"ticker": "issuer_ticker"})
    w["ticker"] = tick[b]
    w["is_issuer"] = w.ticker == w.issuer_ticker
    w["sector_id"] = sector[b].astype("int8")
    w["price_date"], w["pre_start"], w["label_end"] = d[b], d[b - 5], d[b + 20]
    w["cutoff_date"] = w.published_date
    w["split"] = np.array(SPLITS)[split(d[b])]
    for name, value in zip(FEATURES, x[b].T):
        w[name] = value
    # Preserve the actual event path, including both endpoint sessions.
    path = x[b[:, None] + np.arange(-5, 21), 0]
    w = pd.concat([w, pd.DataFrame(path, columns=WINDOW)], axis=1)
    w["pre_ret_5d"], w["pre_vol_20d"] = x[b, 1], x[b, 4]
    w["post_ret_5d"], w["post_ret_20d"] = x[b + 5, 1], x[b + 20, 2]
    w["post_vol_20d"] = y[b, 0]
    w["vol_ratio"] = y[b, 0] / np.maximum(x[b, 4], 1e-6)
    w["reaction_class"] = y[b, 2].astype("int8")
    w["index_ret_5d"] = sec5[b].astype("float32")
    w["index_name"] = "equal_weight_sector"
    w.loc[w.sector_id == 11, "index_name"] = "unclassified_basket"
    if market == "US":
        for s, etf in enumerate(ETFS):
            match = (tick == etf) & (p.permno.to_numpy() == np.roll(p.permno.to_numpy(), 4))
            match[:4] = False
            if match.any():
                series = pd.Series(x[match, 1], index=d[match]).groupby(level=0).first()
                move = series.reindex(d[b]).to_numpy()
                use = (sector[b] == s) & np.isfinite(move)
                w.loc[use, "index_ret_5d"] = move[use]
                w.loc[use, "index_name"] = etf
    return w.drop_duplicates(["event_id", "ticker"])


def save_sequences(out, frames, paths):
    table = pd.concat(frames, ignore_index=True)
    table.to_parquet(out / "multires_timeseries.parquet", index=False)
    with zipfile.ZipFile(
        out / "ts_tensors.npz", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as archive:

        def save(name, arr):
            with archive.open(name + ".npy", "w", force_zip64=True) as fd:
                np.lib.format.write_array(fd, np.asarray(arr), allow_pickle=False)

        for s in SPLITS:
            part = table[table.split == s]
            if part.empty:
                raise ValueError(f"no usable {s} sequences")
            # Stream neighboring windows into DEFLATE so overlaps compress well.
            with archive.open(f"X_{s}.npy", "w", force_zip64=True) as fd:
                np.lib.format.write_array_header_1_0(
                    fd, dict(descr="<f4", fortran_order=False, shape=(len(part), 32, 10))
                )
                for path in paths[s]:
                    with path.open("rb") as src:
                        while chunk := src.read(1 << 20):
                            fd.write(chunk)
            save(f"N_{s}", len(part))
            save(f"y_{s}", part[list(TARGETS)].to_numpy("float32"))
            for col in ("cutoff_date", "label_end"):
                save(f"{col}_{s}", days(part[col]))
        save("features", FEATURES)
        save("targets", TARGETS)


def construct(out, root, fake, smoke, tmp):
    paths = {s: [] for s in SPLITS}
    counts = [0, 0, 0]
    frames, events = [], []
    for step, (m, p, f, year, train_years) in enumerate(batches(root, fake, smoke)):
        x, y, ok, seq, sec5 = features(p)
        w = align(m, p, f, x, y, ok, sec5)
        if w is not None:
            events.append(w)
        print(m, year, "windows", len(w) if w is not None else 0, flush=True)
        d = days(p.date)
        if year is not None:
            seq &= (d >= np.datetime64(f"{year}-01-01")) & (d < np.datetime64(f"{year + 1}-01-01"))
        which = split(d)
        for k, s in enumerate(SPLITS):
            avail = np.flatnonzero(seq & (which == k))
            share = 0.8 if m == "US" else 1.0
            remaining = int([1400000, 300000, 300000][k] * share) - counts[k]
            quota = [
                int(np.ceil(1400000 * (0.8 if m == "US" else 0.2) / max(1, train_years))),
                300000,
                100000 if year == 2024 else 300000,
            ][k]
            n = min(len(avail), 64 if smoke else min(quota, remaining))
            if not n:
                continue
            # Sample contiguous blocks, keeping all windows inside a single security.
            width = 64
            blocks = (n + width - 1) // width
            starts = np.linspace(0, max(0, len(avail) - width), blocks, dtype=int)
            ids = avail[(starts[:, None] + np.arange(width)).ravel()[:n]]
            if len(np.unique(ids)) != n:
                ids = avail[:n]
            path = tmp / f"{step}-{s}"
            paths[s].append(path)
            with path.open("wb") as stream:
                for j in range(0, n, 8192):
                    x[ids[j : j + 8192, None] + np.arange(-31, 1)].tofile(stream)
            frame = pd.DataFrame(x[ids], columns=FEATURES)
            for name, vals in zip(TARGETS, y[ids].T):
                frame[name] = vals.astype("int8") if name.endswith("label") else vals
            frames.append(
                frame.assign(
                    market=m,
                    ticker=p.ticker.to_numpy()[ids],
                    sector_id=p.sector_id.to_numpy()[ids],
                    split=s,
                    input_start=d[ids - 31],
                    cutoff_date=d[ids],
                    label_end=d[ids + 20],
                )
            )
            counts[k] += n
        del x, y, p, ok, seq, sec5
    if not events:
        raise ValueError("no aligned filing windows")
    save_sequences(out, frames, paths)
    frames.clear()
    w = pd.concat(events, ignore_index=True)
    events.clear()
    issuer = w[w.is_issuer].sort_values(["cutoff_date", "event_id"], ignore_index=True)
    if not smoke:
        peers = w[~w.is_issuer]
        limit = max(0, 1_100_000 - len(issuer))
        if len(peers) > limit:
            peers = peers.iloc[np.linspace(0, len(peers) - 1, limit, dtype=int)]
        w = pd.concat([issuer, peers], ignore_index=True)
    w.to_parquet(out / "event_windows.parquet", index=False)
    return issuer.drop(columns=list(WINDOW))


def previous_reactions(e):
    """Most recently matured different ticker in the same market and sector."""
    group = e.sector_id.to_numpy(dtype=int) + 12 * (e.market.to_numpy() == "KR")
    end = date_key(group, e.label_end)
    order = end.argsort(kind="stable")
    pos = np.searchsorted(end[order], date_key(group, e.cutoff_date), side="right") - 1
    peer = np.full(len(e), -1, dtype=int)
    t = e.ticker.to_numpy()
    for lag in range(16):
        j = order[(pos - lag).clip(min=0)]
        good = (pos >= lag) & (group[j] == group) & (t[j] != t) & (peer == -1)
        peer[good] = j[good]
    return peer


def graph(out, e, peer):
    n = len(e)
    has = peer >= 0
    j = peer.clip(min=0)
    dates = days(e.cutoff_date)
    # Five nodes per snapshot. A reaction node without a mature observation
    # stays isolated. No global reverse arcs can leak across snapshots.
    x = np.zeros((n, 5, 16), dtype="float32")
    x[:, :, 11:] = np.eye(5, dtype="float32")
    x[:, 0, :10] = e[list(FEATURES)].to_numpy()
    x[:, 0, 10] = e.sector_id / 11
    x[:, 1, 0] = e.ret_5d - e.sector_rel_5d
    x[:, 1, 1] = e.ret_20d - e.sector_rel_20d
    x[:, 1, 10] = e.sector_id / 11
    x[:, 2, 0] = e.index_ret_5d
    x[:, 3, 0] = (days(e.published_date) - days(e.period_end)) / DAY / 365
    x[:, 3, 1] = e.market == "KR"
    x[has, 4, :3] = e[["post_ret_5d", "post_ret_20d", "vol_ratio"]].to_numpy()[j[has]]
    x[has, 4, 3] = (dates[has] - days(e.label_end)[j[has]]) / DAY / 365
    idx = np.arange(n)
    row = np.concatenate([idx, idx, idx, idx[has]])
    rel = np.repeat(np.arange(4, dtype="int8"), [n, n, n, has.sum()])
    src = row * 5 + np.array([0, 1, 3, 4])[rel]
    dst = row * 5 + np.array([1, 2, 0, 0])[rel]
    published = days(e.published_date)
    # Weekend releases are only observable as of publication, even though
    # the latest available close was Friday.
    available = published[row].copy()
    available[rel == 3] = days(e.label_end)[j[has]]
    ev = e.event_id.to_numpy()
    evidence = ev[row].copy()
    evidence[rel == 3] = ev[j[has]]
    edge = pd.DataFrame(
        dict(
            src=src,
            dst=dst,
            edge_type=pd.Categorical.from_codes(rel, RELATIONS),
            event_id=ev[row],
            evidence_event_id=evidence,
            published_date=available,
            cutoff_date=published[row],
            split=e.split.to_numpy()[row],
        )
    )
    edge.to_parquet(out / "event_graph_edges.parquet", index=False)
    masks = {s + "_mask": e.split.to_numpy() == s for s in SPLITS}
    np.savez_compressed(
        out / "graph_tensors.npz",
        x=x.reshape(-1, 16),
        node_type=np.tile(np.arange(5, dtype="int8"), n),
        node_types=["Ticker", "Sector", "ETF/Index", "FilingEvent", "Reaction"],
        edge_index=np.stack([src, dst]),
        edge_type=rel,
        edge_types=RELATIONS,
        edge_date=available,
        event_index=idx * 5 + 3,
        event_id=ev,
        cutoff_date=published,
        label_end=days(e.label_end),
        vol_expansion=(e.vol_ratio.to_numpy() >= 1.25).astype("int64"),
        reaction_class=e.reaction_class.to_numpy(dtype="int64"),
        **masks,
    )


def chats(out, e, peer, smoke):
    count = [48, 12, 12, 6] if smoke else [16000, 2000, 2000, 300]
    rng = np.random.default_rng(263)
    dates = days(e.published_date)
    pools = [rng.permutation(np.flatnonzero((split(dates) == k) & (peer >= 0))) for k in range(3)]
    hold = pools[2][dates[pools[2]] <= np.datetime64("2025-12-31")][: count[3]]
    pools[2] = pools[2][~np.isin(pools[2], hold)]
    pools.append(hold)
    data = {k: e[k].to_numpy() for k in e.columns}
    for file, pool, size in zip(CHAT_FILES, pools, count):
        if len(pool) < size and not smoke:
            raise ValueError(f"{file}: only {len(pool)} eligible examples")
        with (out / file).open("w", encoding="utf8") as stream:
            for i in pool[:size]:
                j = peer[i]
                ticker = data["ticker"][i]
                sector = SECTORS[data["sector_id"][i]]
                cutoff = str(dates[i])
                fid, pid = int(data["event_id"][i]), int(data["event_id"][j])
                index = data["index_name"][i]
                neighbor = data["ticker"][j]
                stats = {name: round(float(data[name][i]), 6) for name in FEATURES}
                prompt = {
                    "Ticker": ticker,
                    "Sector": sector,
                    "Cutoff Date": cutoff,
                    "Multi-Res TimeSeries": stats,
                    "1-hop": {
                        "peer": neighbor,
                        "event_id": pid,
                        "reaction_5d": float(data["post_ret_5d"][j]),
                        "observed_by": str(np.datetime64(data["label_end"][j], "D")),
                    },
                    "2-hop": {"sector ETF/index": index, "move_5d": float(data["index_ret_5d"][i])},
                    "filing_events": [
                        {"event_id": fid, "published_date": cutoff, "source": data["source"][i]},
                        {"event_id": pid, "published_date": str(dates[j]), "source": data["source"][j]},
                    ],
                }
                regime = ["CALM", "TRANSITION", "STRESS"][
                    int(np.digitize(stats["vol_20d"], [0.012, 0.025]))
                ]
                impact = ["LOW_IMPACT", "VOL_EXPANSION", "SHOCK"][data["reaction_class"][i]]
                summary = (
                    f"{ticker}의 최근 5거래일 수익률은 {stats['ret_5d']:.2%}, "
                    f"20일 일간 변동성은 {stats['vol_20d']:.2%}입니다. "
                    f"{neighbor}의 이전 공시 후 5일 수익률은 {data['post_ret_5d'][j]:.2%}였고 "
                    f"비교 지수의 최근 5일 변동률은 {data['index_ret_5d'][i]:.2%}입니다."
                )
                answer = dict(
                    cutoff_date=cutoff,
                    ticker=ticker,
                    sector=sector,
                    market_regime=regime,
                    event_impact_direction=impact,
                    graph_neighbors_cited=[neighbor, index],
                    evidence_events_cited=[fid, pid],
                    temporal_cutoff_verified=True,
                    summary_ko=summary,
                    disclaimer=DISCLAIMER,
                )
                messages = [
                    {
                        "role": "system",
                        "content": "기준일 정보로 시장 국면과 향후 공시 충격을 예측하고 근거를 한국어 JSON으로 작성하세요.",
                    },
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                    {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
                ]
                reference = dict(
                    regime=regime,
                    impact=impact,
                    graph_neighbors=[neighbor, index],
                    evidence_event_ids=[str(fid), str(pid)],
                )
                record = dict(
                    event_id=fid,
                    ticker=ticker,
                    cutoff_date=cutoff,
                    messages=messages,
                    reference=reference,
                )
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def commerce(out, smoke):
    rng = np.random.default_rng(263)
    n = 1000 if smoke else 100000
    t = np.arange(n) % 1000
    d = np.datetime64("2023-01-01") + t * DAY
    campaign = rng.random(n) < 0.08
    anomaly = rng.random(n) < 0.025
    active = rng.poisson(1500 + 250 * np.sin(2 * np.pi * t / 7) + 500 * campaign)
    conv = rng.beta(20, 400, n) * (1 + 0.3 * campaign) * np.where(anomaly, 0.15, 1.0)
    gmv = rng.binomial(active, conv) * rng.gamma(12, 5, n)
    pd.DataFrame(
        dict(
            store_id=np.arange(n) // 1000,
            date=d,
            active_users=active,
            gmv=gmv,
            inventory_turnover=gmv / rng.uniform(20000, 50000, n),
            customer_churn=rng.beta(2, 98, n),
            conversion_rate=conv,
            campaign_event=campaign,
            anomaly_label=anomaly,
            split=np.array(SPLITS)[split(d)],
            source="SYNTHETIC",
        )
    ).to_parquet(out / "commercetime_ops.parquet", index=False)


def audit_corpus(out_dir, *, scale=None, synthetic_smoke=False):
    """Fail closed on chronology, changed evidence, unaligned tensors or bad hashes."""
    out = Path(out_dir)
    manifest = out / "corpus_manifest.json"
    old = json.loads(manifest.read_text()) if scale is None and manifest.exists() else {}
    scale = scale or old.get("scale", "smoke")
    synthetic_smoke = old.get("synthetic_smoke", synthetic_smoke)
    counts = {}
    distribution = {}

    def check(condition, detail):
        if not np.all(condition):
            raise ValueError("corpus audit: " + detail)

    for name in TABLES:
        table = pq.ParquetFile(out / (name + ".parquet"))
        counts[name] = table.metadata.num_rows
        group = np.zeros(3, dtype=int)
        for batch in table.iter_batches(100000):
            b = batch.to_pandas()
            d = days(b.date if name == "commercetime_ops" else b.cutoff_date)
            k = split(d)
            check(~np.isnat(d) & (np.array(SPLITS)[k] == b.split.to_numpy()), name + " split")
            group += np.bincount(k, minlength=3)
            if "label_end" in b:
                end = days(b.label_end)
                check((d < end) & (split(end) == k), name + " label crosses split")
            if name == "event_windows":
                path = b[list(WINDOW)].to_numpy(dtype=float)
                check(
                    np.allclose(path[:, 6:].std(axis=1), b.post_vol_20d, atol=1e-6)
                    and np.allclose(np.prod(1 + path[:, 6:11], axis=1) - 1, b.post_ret_5d, atol=1e-6)
                    and np.allclose(np.prod(1 + path[:, 1:6], axis=1) - 1, b.pre_ret_5d, atol=1e-6),
                    "misaligned reaction window",
                )
                pub = days(b.published_date)
                check(
                    (days(b.period_end) <= pub)
                    & (pub == d)
                    & (days(b.price_date) <= d)
                    & (pub < end)
                    & (split(pub) == k)
                    & (days(b.pre_start) < d),
                    "filing window",
                )
            if name == "multires_timeseries":
                check(days(b.input_start) < d, "sequence times")
            if name == "event_graph_edges":
                check(days(b.published_date) <= d, "future edge")
        distribution[name] = dict(zip(SPLITS, group.tolist()))
    ts = pd.read_parquet(out / "multires_timeseries.parquet")
    with np.load(out / "ts_tensors.npz") as z:
        for s in SPLITS:
            t = ts[ts.split == s]
            x = z["X_" + s]
            check(x.shape == (len(t), 32, 10) and x.dtype == np.float32, "tensor shape")
            check(np.isfinite(x).all() and np.array_equal(x[:, -1], t[list(FEATURES)]), "tensor inputs")
            check(np.array_equal(z["y_" + s], t[list(TARGETS)]), "tensor labels")
            for field in ("label_end", "cutoff_date"):
                check(z[field + "_" + s] == days(t[field]), "sequence dates")
            del x
    del ts
    window_file = out / "event_windows.parquet"
    cols = [name for name in pq.ParquetFile(window_file).schema_arrow.names if name not in WINDOW]
    e = pd.read_parquet(window_file, columns=cols, filters=[("is_issuer", "=", True)])
    e = e.sort_values(["cutoff_date", "event_id"], ignore_index=True)
    check(e.event_id.is_unique, "duplicate issuers")
    dates = days(e.published_date)
    peer = previous_reactions(e)
    with np.load(out / "graph_tensors.npz") as g:
        check(g["event_id"] == e.event_id.to_numpy(), "graph ids")
        check((g["cutoff_date"] == dates) & (g["label_end"] == days(e.label_end)), "graph dates")
        for i, s in enumerate(SPLITS):
            check(g[s + "_mask"] == (split(dates) == i), "graph split")
        src, dst = g["edge_index"]
        check((src // 5 == dst // 5) & (g["edge_date"] <= dates[dst // 5]), "graph chronology")
        co = g["edge_type"] == 3
        check(g["edge_date"][co] == days(e.label_end)[peer[peer >= 0]], "reaction maturity")
        check(g["x"][::5, :10] == e[list(FEATURES)].to_numpy(), "graph inputs")
        check(g["reaction_class"] == e.reaction_class.to_numpy(), "reaction labels")
        check(g["vol_expansion"] == (e.vol_ratio.to_numpy() >= 1.25), "expansion labels")
        check(
            g["x"][4::5, :3][peer >= 0]
            == e[["post_ret_5d", "post_ret_20d", "vol_ratio"]].to_numpy()[peer[peer >= 0]],
            "peer evidence",
        )
        edge = pd.read_parquet(out / "event_graph_edges.parquet")
        check(
            (edge.src.to_numpy() == src)
            & (edge.dst.to_numpy() == dst)
            & (edge.event_id.to_numpy() == e.event_id.to_numpy()[dst // 5])
            & (edge.edge_type.to_numpy() == np.array(RELATIONS)[g["edge_type"]])
            & (days(edge.published_date) == g["edge_date"])
            & (days(edge.cutoff_date) == dates[dst // 5]),
            "edge provenance",
        )
        check(
            edge.evidence_event_id.to_numpy()[co] == e.event_id.to_numpy()[peer[peer >= 0]], "peer ids"
        )
    ids = pd.Index(e.event_id)
    summaries = e[list(FEATURES)].to_numpy()
    used = set()
    for k, file in enumerate(CHAT_FILES):
        n = 0
        with (out / file).open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                prompt, answer = [json.loads(msg["content"]) for msg in row["messages"][1:]]
                i = ids.get_loc(row["event_id"])
                cut = prompt["Cutoff Date"]
                j = peer[i]
                check(
                    str(dates[i]) == cut == answer["cutoff_date"] == row["cutoff_date"]
                    and j >= 0
                    and prompt["1-hop"]["event_id"] == ids[j]
                    and prompt["1-hop"]["observed_by"]
                    == str(np.datetime64(e.label_end.iat[j], "D"))
                    <= cut
                    and all(
                        a["published_date"] == str(dates[ids.get_loc(a["event_id"])]) <= cut
                        for a in prompt["filing_events"]
                    ),
                    "future prompt",
                )
                check(
                    answer["temporal_cutoff_verified"] is True
                    and answer["evidence_events_cited"] == [ids[i], ids[j]]
                    and prompt["Multi-Res TimeSeries"]
                    == {name: round(float(v), 6) for name, v in zip(FEATURES, summaries[i])},
                    "prompt evidence",
                )
                check(
                    i not in used and split([cut])[0] == min(k, 2) and (k != 3 or cut <= "2025-12-31"),
                    "chat overlap or split",
                )
                used.add(i)
                n += 1
        counts[file] = n
    if scale == "full":
        check(
            distribution["multires_timeseries"] == dict(train=1400000, val=300000, test=300000),
            "sequence allocation",
        )
        check(sum(counts.values()) >= 3_600_000, "corpus size")
        for name, floor in zip(TABLES, [2000000, 1100000, 500000, 100000]):
            check(counts[name] >= floor, f"insufficient real coverage for {name}: {counts[name]}")
        check([counts[f] for f in CHAT_FILES] == [16000, 2000, 2000, 300], "chat counts")
    files = [n + ".parquet" for n in TABLES] + CHAT_FILES + ["graph_tensors.npz", "ts_tensors.npz"]
    hashes = {n: sha256(out / n) for n in files}
    check(not old or hashes == old["sha256"], "SHA-256 mismatch")
    result = dict(
        name="MarketTime-FinText-TimeSeries Corpus v1.0",
        scale=scale,
        synthetic_smoke=synthetic_smoke,
        counts=counts,
        total_samples=sum(counts.values()),
        issuer_events=len(e),
        issuer_by_source=e.source.value_counts().to_dict(),
        split_counts=distribution,
        temporal_leakage=0,
        sha256=hashes,
        commerce_source="synthetic",
        event_window_key=["event_id", "ticker"],
        features=FEATURES,
        targets=TARGETS,
        sector_names=SECTORS,
        split_boundaries=["2024-01-01", "2024-10-01"],
        regime_vol_thresholds=[0.012, 0.025],
        expansion_ratio=1.25,
        shock_abs_abnormal=0.08,
        index_sources=e.index_name.value_counts().to_dict(),
    )
    write_json(manifest, result)
    return result


def build_corpus(data_root=None, out_dir=None, scale="smoke", synthetic_smoke=False):
    if scale not in ("smoke", "full") or (synthetic_smoke and scale != "smoke"):
        raise ValueError("synthetic data may only be used for smoke tests")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(data_root or "/home/work/h200-work/canslim-precompute/project/data")
    smoke = scale == "smoke"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        e = construct(out, root, synthetic_smoke, smoke, Path(tmp))
    peer = previous_reactions(e)
    graph(out, e, peer)
    chats(out, e, peer, smoke)
    commerce(out, smoke)
    return audit_corpus(out, scale=scale, synthetic_smoke=synthetic_smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scale", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--synthetic-smoke", action="store_true")

    def build(a):
        report = build_corpus(a.data_root, a.out_dir, a.scale, a.synthetic_smoke)
        print(json.dumps(report["counts"]))

    run_cli("markettime_agent.corpus_builder", parser, build)


if __name__ == "__main__":
    main()
