"""CommerceTime. Deterministic daily scenarios and trailing robust anomaly scores."""

from datetime import date, timedelta
import math
from statistics import median

# KRW GMV, turns/day, churn %, DAU, conversion %, refund %, primary incident.
DOMAINS = {
    "fashion": ("이커머스 패션몰", 72000000, 0.09, 1.7, 24600, 3.5, 6.4, "프로모션"),
    "food": ("B2B 식자재 유통", 185000000, 0.64, 0.45, 2800, 24.0, 1.3, "물류지연"),
    "beauty": ("D2C 뷰티 브랜드", 48000000, 0.13, 1.2, 15800, 4.8, 2.6, "경쟁사 세일"),
    "saas": ("구독형 SaaS", 31000000, None, 0.28, 48100, 2.1, 0.7, "결제장애"),
    "logistics": ("프랜차이즈 물류센터", 270000000, 0.46, 0.25, 1540, 38.0, 0.9, "물류지연"),
}
METRICS = {
    "gmv": ("거래액", "원"),
    "inventory_turnover": ("재고 회전율", "회"),
    "churn_rate": ("이탈률", "%"),
    "dau": ("활성 사용자", "명"),
    "conversion_rate": ("전환율", "%"),
    "refund_rate": ("환불률", "%"),
}
IMPACTS = {
    "프로모션": (1.82, 1.52, 0.96, 1.66, 1.41, 1.12),
    "물류지연": (0.71, 0.42, 1.2, 0.95, 0.83, 3.8),
    "결제장애": (0.33, 0.54, 1.8, 0.98, 0.27, 3.1),
    "경쟁사 세일": (0.64, 0.73, 1.9, 0.77, 0.56, 1.05),
}
CHECKS = {
    "프로모션": "행사 상품의 잔여 재고와 출고 여력을 대조하세요.",
    "물류지연": "지연 출고 건과 환불 접수 건을 주문번호로 대조하세요.",
    "결제장애": "결제사별 승인 실패율과 재시도 성공 건수를 확인하세요.",
    "경쟁사 세일": "유입 채널별 이탈률과 가격 변경 이력을 비교하세요.",
}


def detect_anomalies(series, window=14):
    """Compare only against preceding observations. A floor bounds near-zero MAD."""
    found = []
    for i in range(window, len(series)):
        row = series[i]
        for key in METRICS:
            value = row[key]
            if value is None:
                continue
            history = [item[key] for item in series[i - window : i] if item[key] is not None]
            if not history:
                continue
            center = median(history)
            scale = max(1.4826 * median(abs(x - center) for x in history), abs(center) * 0.05, 1e-6)
            z = (value - center) / scale
            if abs(z) >= 3.5:
                found.append(
                    dict(
                        date=row["date"], metric=key, baseline=round(center, 4), value=value, z=round(z, 2)
                    )
                )
    return found


class CommerceTime:
    domains = DOMAINS

    def analyze(self, domain="fashion", cutoff_date="2025-12-31", days=30):
        domain = next((k for k, v in DOMAINS.items() if v[0] == domain), domain)
        if domain not in DOMAINS or not 21 <= days <= 365:
            raise ValueError("Expected a known domain and 21 to 365 days")
        name, *levels, primary = DOMAINS[domain]
        end = date.fromisoformat(cutoff_date)
        events, series = [], []
        # Anchor incidents to calendar dates so moving the cutoff preserves history.
        for offset in reversed(range(days + 14)):
            day = end - timedelta(days=offset)
            stamp = day.isoformat()
            phase = (date(2025, 12, 31) - day).days % 28
            kind = {
                0: primary,
                7: "프로모션",
                14: "경쟁사 세일",
                21: "결제장애" if primary == "물류지연" else "물류지연",
            }.get(phase)
            row = {"date": stamp}
            if kind and offset < days:
                events.append(
                    dict(
                        id=f"CT-{domain.upper()}-{day:%Y%m%d}",
                        date=stamp,
                        label=kind,
                        type="OperationalEvent",
                    )
                )
            for j, (key, level) in enumerate(zip(METRICS, levels)):
                drift = (
                    1
                    + 0.065 * math.sin(day.toordinal() * 0.8976 + j)
                    + 0.02 * math.cos(day.toordinal() * 0.37)
                )
                multiplier = IMPACTS[kind][j] if kind else 1
                value = None if level is None else level * drift * multiplier
                row[key] = (
                    None if value is None else round(value) if key in ("dau", "gmv") else round(value, 4)
                )
            series.append(row)
        anomalies = detect_anomalies(series)
        nodes = [dict(id=domain, label=name, type="Business"), *events]
        edges = [dict(source=domain, target=e["id"], relation="observed") for e in events]
        by_date = {e["date"]: e for e in events}
        for anomaly in anomalies:
            event = by_date.get(anomaly["date"])
            node = f"{anomaly['date']}-{anomaly['metric']}"
            anomaly["event_id"] = event["id"] if event else None
            nodes.append(dict(id=node, label=METRICS[anomaly["metric"]][0], type="Anomaly", **anomaly))
            edges.append(dict(source=event["id"] if event else domain, target=node, relation="same_day"))
        lines = []
        for event in reversed(events):
            changes = sorted(
                (a for a in anomalies if a["event_id"] == event["id"]), key=lambda a: -abs(a["z"])
            )
            if not changes:
                continue
            a = changes[0]
            label, unit = METRICS[a["metric"]]
            lines.append(
                f"{event['date']} {event['label']} 당일 {label} 지표가 직전 14일 중앙값 "
                f"{a['baseline']:,}{unit} 대비 {a['value']:,}{unit}까지 "
                f"{'상승' if a['z'] > 0 else '하락'}했습니다. "
                f"{CHECKS[event['label']]} [{event['id']}]"
            )
        return dict(
            domain=domain,
            name=name,
            cutoff_date=cutoff_date,
            series=series[-days:],
            events=events,
            anomalies=anomalies,
            graph=dict(nodes=nodes, edges=edges),
            report="\n".join(lines) or "동일 날짜에 관측된 이상징후가 없습니다.",
            synthetic=True,
        )


def analyze_commerce(domain="fashion", cutoff_date="2025-12-31", days=30):
    return CommerceTime().analyze(domain, cutoff_date, days)
