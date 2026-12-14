from __future__ import annotations

import calendar
import csv
import gzip
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from ecom_lakehouse.config import MonthSpec, PipelineConfig, RuntimeSettings

console = Console()

# Realistic category taxonomy + price distribution parameters (log-normal mu, sigma)
SYNTHETIC_CATALOG: list[tuple[int, str, list[str], float, float, float]] = [
    # (cat_id, category_code, brands, base_price_mean, price_std, covid_multiplier)
    (2053013555631882655, "electronics.smartphone", ["apple", "samsung", "xiaomi", "huawei", "oppo"], 520.0, 380.0, 1.05),
    (2053013553559896355, "electronics.video.tv", ["lg", "samsung", "sony", "tcl"], 780.0, 490.0, 1.20),
    (2053013558920217191, "computers.notebook", ["apple", "lenovo", "asus", "hp", "acer"], 980.0, 520.0, 1.65),
    (2053013563911439225, "appliances.kitchen.refrigerators", ["bosch", "lg", "beko", "indesit"], 640.0, 340.0, 1.45),
    (2053013563651392361, "appliances.environment.vacuum", ["dyson", "philips", "xiaomi", "karcher"], 260.0, 170.0, 1.35),
    (2053013554415534427, "apparel.shoes", ["nike", "adidas", "puma", "reebok"], 95.0, 48.0, 0.70),
    (2053013563173241677, "furniture.bedroom.bed", ["ikea", "askona", "ormatek"], 410.0, 210.0, 1.15),
    (2053013553341792533, "sport.bicycle", ["stels", "giant", "merida", "cube"], 360.0, 220.0, 1.40),
    (2053013552293216471, "auto.accessories.player", ["pioneer", "kenwood", "sony", "jvc"], 145.0, 85.0, 0.75),
    (2053013554658804075, "electronics.audio.headphone", ["apple", "sony", "jbl", "xiaomi"], 130.0, 95.0, 1.25),
]


def download_month(
    spec: MonthSpec,
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    force: bool = False,
) -> Path:
    """Stream-download a compressed .csv.gz month file with HTTP Range resume support."""
    settings.ensure_dirs()
    dest = settings.bronze_dir / f"{spec.file_stem}.csv.gz"
    part = settings.bronze_dir / f"{spec.file_stem}.csv.gz.part"
    url = spec.mirror_url(cfg.mirror_base_url)

    if dest.exists() and not force:
        console.print(f"[green]✓ Skipping {spec.id}[/green] (already exists at {dest})")
        return dest

    existing_bytes = part.stat().st_size if part.exists() and not force else 0
    headers = {"User-Agent": "ecommerce-behavior-lakehouse/1.0"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    console.print(f"[cyan]↓ Downloading {spec.id}[/cyan] from {url}")
    with httpx.Client(timeout=httpx.Timeout(60.0, read=120.0), follow_redirects=True) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416:
                part.replace(dest)
                return dest
            resp.raise_for_status()
            is_partial = resp.status_code == 206
            mode = "ab" if is_partial else "wb"
            if not is_partial:
                existing_bytes = 0

            content_length = int(resp.headers.get("Content-Length", "0"))
            total_size = existing_bytes + content_length if content_length > 0 else None

            with (
                open(part, mode) as out_f,
                Progress(
                    TextColumn("[bold blue]{task.description}"),
                    BarColumn(),
                    DownloadColumn(),
                    TransferSpeedColumn(),
                    console=console,
                ) as progress,
            ):
                task = progress.add_task(spec.file_stem, total=total_size, completed=existing_bytes)
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        out_f.write(chunk)
                        progress.advance(task, len(chunk))

    part.replace(dest)
    console.print(f"[green]✓ Downloaded {dest.name}[/green] ({dest.stat().st_size / (1024**3):.2f} GB)")
    return dest


def generate_synthetic_lakehouse(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    n_users: int = 3500,
    n_products: int = 500,
    seed: int = 42,
    force: bool = True,
) -> list[Path]:
    """
    Generate a deterministic, realistic 7-month compressed Bronze dataset (.csv.gz)
    mirroring REES46 schema, seasonality, missingness, luxury prices (> $803),
    scraper bots, user-item latent clusters, and a Mar-Apr 2020 COVID-19 demand shift.
    """
    settings.ensure_dirs()
    rng = np.random.default_rng(seed)

    # 1. Build product catalog with realistic prices up to ~$2,200
    products: list[dict[str, object]] = []
    prod_by_cat: dict[int, list[int]] = {i: [] for i in range(len(SYNTHETIC_CATALOG))}
    for pid in range(1000001, 1000001 + n_products):
        cat_idx = int(rng.integers(0, len(SYNTHETIC_CATALOG)))
        cat_id, cat_code, brands, p_mean, p_std, _ = SYNTHETIC_CATALOG[cat_idx]
        price = float(np.clip(rng.normal(p_mean, p_std), 9.99, 2299.99))
        # Ensure luxury electronics exist well above the old buggy $803.28 cap
        if cat_idx in (0, 1, 2) and rng.random() < 0.35:
            price = float(rng.uniform(850.0, 2250.0))
        brand = str(rng.choice(brands))
        # Popularity weight (Zipf-like)
        pop_weight = float(rng.pareto(1.8) + 0.5)
        products.append(
            {
                "product_id": pid,
                "cat_idx": cat_idx,
                "category_id": cat_id,
                "category_code": cat_code,
                "brand": brand,
                "price": round(price, 2),
                "pop_weight": pop_weight,
            }
        )
        prod_by_cat[cat_idx].append(len(products) - 1)

    cat_prod_probs: dict[int, np.ndarray] = {}
    for c_idx, idxs in prod_by_cat.items():
        w = np.array([products[i]["pop_weight"] for i in idxs], dtype=float)
        cat_prod_probs[c_idx] = w / w.sum()

    # 2. Build user population with distinct latent personas + preferred category pair
    # Personas: 0=Champion/VIP (10%), 1=High-Intent (20%), 2=Casual (55%), 3=One-Timer (14%), 4=Bot (1%)
    user_ids = np.arange(500000001, 500000001 + n_users, dtype=np.int64)
    personas = rng.choice([0, 1, 2, 3, 4], size=n_users, p=[0.10, 0.20, 0.55, 0.14, 0.01])
    # Ensure at least 8 bots for robust testing
    n_bots = max(8, int((personas == 4).sum()))
    personas[-n_bots:] = 4

    user_pref_cat1 = rng.integers(0, len(SYNTHETIC_CATALOG), size=n_users)
    user_pref_cat2 = (user_pref_cat1 + rng.integers(1, 3, size=n_users)) % len(SYNTHETIC_CATALOG)
    # Assign each user a small set of affinity product indices within preferred categories
    user_fav_prods: list[list[int]] = []
    for u_idx in range(n_users):
        c1, c2 = int(user_pref_cat1[u_idx]), int(user_pref_cat2[u_idx])
        pool = prod_by_cat[c1] + prod_by_cat[c2]
        k_fav = min(6, len(pool))
        user_fav_prods.append(rng.choice(pool, size=k_fav, replace=False).tolist())

    # Hour-of-day weights (UTC: peaks afternoon/evening 14-19h)
    hour_weights = np.array(
        [0.012, 0.010, 0.012, 0.018, 0.028, 0.038, 0.046, 0.050,
         0.052, 0.053, 0.052, 0.051, 0.054, 0.060, 0.068, 0.074,
         0.076, 0.066, 0.055, 0.044, 0.032, 0.022, 0.015, 0.012],
        dtype=float,
    )
    hour_weights /= hour_weights.sum()

    # Day-of-week weights (Mon=0..Sun=6: Fri/Sat/Sun slightly higher)
    dow_weights = np.array([0.96, 0.94, 0.95, 0.98, 1.08, 1.07, 1.02], dtype=float)

    written_paths: list[Path] = []
    session_counter = 1

    for spec in cfg.months:
        dest = settings.bronze_dir / f"{spec.file_stem}.csv.gz"
        if dest.exists() and not force:
            written_paths.append(dest)
            continue

        year, month = map(int, spec.id.split("-"))
        n_days = calendar.monthrange(year, month)[1]
        month_max_dt = datetime(year, month, n_days, 23, 59, 59)
        is_covid = spec.id in ("2020-03", "2020-04")
        # Seasonal volume boost in Nov (Black Friday), Dec (Holidays), Mar-Apr (COVID lockdown)
        month_activity_mult = {
            "2019-10": 1.00,
            "2019-11": 1.25,
            "2019-12": 1.20,
            "2020-01": 0.95,
            "2020-02": 0.92,
            "2020-03": 1.10,
            "2020-04": 1.18,
        }.get(spec.id, 1.0)

        # Build day selection weights incorporating DOW pattern
        day_w = np.array(
            [dow_weights[datetime(year, month, d).weekday()] for d in range(1, n_days + 1)],
            dtype=float,
        )
        day_w /= day_w.sum()

        # Category weights adjusted for COVID-19 demand shift in Mar-Apr 2020
        cat_w = np.array(
            [SYNTHETIC_CATALOG[c][5] if is_covid else 1.0 for c in range(len(SYNTHETIC_CATALOG))],
            dtype=float,
        )
        cat_w /= cat_w.sum()

        rows: list[tuple[str, str, int, int, str, str, float, int, str]] = []

        for u_idx in range(n_users):
            uid = int(user_ids[u_idx])
            persona = int(personas[u_idx])

            if persona == 4:
                # Bot: active in ~50% of months, fires a burst of 85 views in 45 seconds with 0 purchases
                if rng.random() > 0.55:
                    continue
                day = int(rng.integers(1, n_days + 1))
                hr = int(rng.integers(0, 24))
                base_dt = datetime(year, month, day, hr, int(rng.integers(0, 58)), 0)
                sess_id = f"sess-bot-{session_counter:09d}"
                session_counter += 1
                burst_n = int(rng.integers(75, 110))
                for step in range(burst_n):
                    p = products[int(rng.integers(0, n_products))]
                    ts_str = (base_dt + timedelta(seconds=int(step % 45))).strftime("%Y-%m-%d %H:%M:%S UTC")
                    rows.append((
                        ts_str,
                        "view",
                        int(p["product_id"]),
                        int(p["category_id"]),
                        str(p["category_code"]),
                        str(p["brand"]),
                        float(p["price"]),
                        uid,
                        sess_id,
                    ))
                continue

            # Human activity probability by persona
            active_prob = {0: 0.85, 1: 0.62, 2: 0.36, 3: 0.14}[persona] * min(1.15, month_activity_mult)
            if rng.random() > min(0.95, active_prob):
                continue

            n_sessions = {
                0: int(rng.integers(3, 7)),
                1: int(rng.integers(2, 5)),
                2: int(rng.integers(1, 3)),
                3: 1,
            }[persona]

            cart_prob = {0: 0.34, 1: 0.22, 2: 0.07, 3: 0.03}[persona]
            buy_given_cart_prob = {0: 0.68, 1: 0.42, 2: 0.20, 3: 0.10}[persona]

            for _ in range(n_sessions):
                day = int(rng.choice(np.arange(1, n_days + 1), p=day_w))
                hr = int(rng.choice(np.arange(24), p=hour_weights))
                minute = int(rng.integers(0, 55))
                sec = int(rng.integers(0, 60))
                t_cur = datetime(year, month, day, hr, minute, sec)
                sess_id = f"sess-{spec.id}-{session_counter:09d}"
                session_counter += 1

                n_views = {
                    0: int(rng.integers(3, 8)),
                    1: int(rng.integers(3, 7)),
                    2: int(rng.integers(2, 5)),
                    3: int(rng.integers(1, 3)),
                }[persona]

                favs = user_fav_prods[u_idx]
                for _v in range(n_views):
                    if rng.random() < 0.68:
                        p = products[int(rng.choice(favs))]
                    else:
                        c_pick = int(rng.choice(len(SYNTHETIC_CATALOG), p=cat_w))
                        p_idx = int(rng.choice(prod_by_cat[c_pick], p=cat_prod_probs[c_pick]))
                        p = products[p_idx]

                    # Realistic missingness & zero-price glitches
                    cat_str = "" if rng.random() < 0.28 else str(p["category_code"])
                    brand_str = "" if rng.random() < 0.13 else str(p["brand"])
                    price_val = 0.0 if rng.random() < 0.004 else float(p["price"])

                    ts_str = t_cur.strftime("%Y-%m-%d %H:%M:%S UTC")
                    rows.append((
                        ts_str,
                        "view",
                        int(p["product_id"]),
                        int(p["category_id"]),
                        cat_str,
                        brand_str,
                        price_val,
                        uid,
                        sess_id,
                    ))

                    # Inject ~0.2% exact duplicates to test deduplication
                    if rng.random() < 0.002:
                        rows.append(rows[-1])

                    if rng.random() < cart_prob:
                        t_cur = min(month_max_dt, t_cur + timedelta(seconds=int(rng.integers(15, 120))))
                        rows.append((
                            t_cur.strftime("%Y-%m-%d %H:%M:%S UTC"),
                            "cart",
                            int(p["product_id"]),
                            int(p["category_id"]),
                            cat_str,
                            brand_str,
                            float(p["price"]),
                            uid,
                            sess_id,
                        ))
                        if rng.random() < buy_given_cart_prob:
                            t_cur = min(month_max_dt, t_cur + timedelta(seconds=int(rng.integers(20, 180))))
                            rows.append((
                                t_cur.strftime("%Y-%m-%d %H:%M:%S UTC"),
                                "purchase",
                                int(p["product_id"]),
                                int(p["category_id"]),
                                cat_str,
                                brand_str,
                                float(p["price"]),
                                uid,
                                sess_id,
                            ))
                    t_cur = min(month_max_dt, t_cur + timedelta(seconds=int(rng.integers(25, 240))))

        # Sort chronologically just like real REES46 clickstream logs
        rows.sort(key=lambda r: r[0])

        with gzip.open(dest, "wt", encoding="utf-8", newline="") as gz:
            writer = csv.writer(gz)
            writer.writerow([
                "event_time",
                "event_type",
                "product_id",
                "category_id",
                "category_code",
                "brand",
                "price",
                "user_id",
                "user_session",
            ])
            writer.writerows(rows)

        written_paths.append(dest)
        console.print(
            f"[green]✓ Generated synthetic {spec.id}[/green]: {len(rows):,} rows -> {dest.name}"
        )

    return written_paths
