"""Dynamic probabilistic budget manager for Facebook ads (demo for a job application).

Every day it splits one budget across ads by Thompson sampling:
1. For each ad it draws one plausible conversion rate from what the ad has shown so far
   (Beta posterior; few data = wide spread = the ad still gets tried).
2. It hands out the budget in 5 zl chunks, each to the ad where the next chunk gains most.
   Gain = margin from sales + reach_value for each 1000 NEW people reached - cost.
   Each ad's impressions flatten as spend rises (audience saturation).
3. It stops spending when no chunk pays back, so the whole budget is not always used.
reach_value = 0 is pure profit; > 0 also pays for future reach (people who see the
brand now and buy later).

  python budget.py simulate [--days 30] [--budget 300] [--reach-value 15] [--seed 1]
  python budget.py plan stats.csv --budget 300 [--margin 0.4] [--reach-value 15]
  python budget.py check

stats.csv: one row per ad, totals for a recent window (e.g. last 14 days), columns
ad,spend,impressions,reach,purchases,revenue  (rename the Ads Manager export columns).
"""
import argparse, csv, math, random, sys

STEP = 5.0         # zl per allocation chunk
PRIOR_K = 5000     # prior strength, in impressions
PRIOR_AOV_N = 2    # prior strength of the average order value, in orders


class Ad:
    def __init__(self, name, spend=0.0, impressions=0, reach=0, purchases=0, revenue=0.0):
        self.name, self.spend, self.impressions = name, spend, impressions
        self.reach, self.purchases, self.revenue = reach, purchases, revenue
        self.days = []  # (spend, impressions) per day, to learn the ad's saturation

    def add(self, spend, impressions, reach, purchases, revenue):
        self.spend += spend; self.impressions += impressions; self.reach += reach
        self.purchases += purchases; self.revenue += revenue
        self.days.append((spend, impressions))


SAT_GRID = (20, 40, 60, 90, 130, 200, 300, 500, 1e9)


def fit_curve(days, k0, sat0):
    """Fit impressions = k * s / (1 + s / sat) to the ad's own days (k = impressions per zl).
    Needs 3 days with at least 2 different spends; otherwise keep the defaults."""
    if len(days) < 3 or len({round(s) for s, _ in days}) < 2:
        return k0, sat0
    best = None
    for sat in SAT_GRID:
        xs = [s / (1 + s / sat) for s, _ in days]
        k = sum(x * y for x, (_, y) in zip(xs, days)) / sum(x * x for x in xs)
        sse = sum((y - k * x) ** 2 for x, (_, y) in zip(xs, days))
        if best is None or sse < best[0]:
            best = (sse, k, sat)
    return best[1], best[2]


def window_sat(ads, days):
    """Daily saturation guess from window totals: double the average daily spend per running ad
    (0-spend, new ads must not dilute it)."""
    return max(STEP, 2 * sum(a.spend for a in ads) / days / max(1, sum(a.spend > 0 for a in ads)))


class Planner:
    def __init__(self, margin=0.4, reach_value=0.0, saturation=300.0, rng=None, window_days=None):
        self.margin, self.reach_value, self.sat = margin, reach_value, saturation
        self.rng = rng or random.Random()
        self.window_days = window_days  # set when ads carry window totals, not daily history

    def _effective_spend(self, a):
        """Spend with the saturation loss taken out, so impressions / this = k of the curve."""
        if self.window_days and not a.days:  # window totals: assume the same spend every day
            return a.spend / (1 + a.spend / self.window_days / self.sat)
        return a.spend  # daily history: fit_curve learns the saturation

    def _pooled(self, ads):
        imp = sum(a.impressions for a in ads); buy = sum(a.purchases for a in ads)
        spend = sum(self._effective_spend(a) for a in ads); rev = sum(a.revenue for a in ads)
        rate = (buy + 1) / (imp + 1000)
        k = imp / spend if spend else 50.0  # impressions per zl (CPM 20 zl)
        aov = rev / buy if buy else 150.0
        return rate, k, aov

    def _ad_terms(self, a, pooled):
        rate, k0, aov0 = pooled
        if a.spend:
            k0 = a.impressions / self._effective_spend(a)
        k, sat = fit_curve(a.days, k0, self.sat)
        aov = (a.revenue + aov0 * PRIOR_AOV_N) / (a.purchases + PRIOR_AOV_N)
        rr = a.reach / a.impressions if a.impressions else 0.6
        alpha = rate * PRIOR_K + a.purchases
        beta = (1 - rate) * PRIOR_K + a.impressions - a.purchases
        return (k, sat, aov, rr), alpha, beta

    @staticmethod
    def impressions(spend, k, sat):
        return k * spend / (1 + spend / sat)

    def value(self, spend, p, curve, with_reach=True):
        k, sat, aov, rr = curve
        per_imp = p * self.margin * aov + (self.reach_value / 1000 * rr if with_reach else 0)
        return self.impressions(spend, k, sat) * per_imp - spend

    def plan(self, ads, budget, draws=2000, floor=0.0):
        """floor: zl every ad gets first (a learning phase, so one unlucky day does not kill an ad)."""
        if not ads:
            return []
        pooled = self._pooled(ads)
        terms = [self._ad_terms(a, pooled) for a in ads]
        sampled = [self.rng.betavariate(al, be) for _, al, be in terms]
        spend = [min(floor, budget / len(ads))] * len(ads)
        for _ in range(int((budget - sum(spend)) // STEP)):
            gains = [self.value(spend[i] + STEP, sampled[i], terms[i][0])
                     - self.value(spend[i], sampled[i], terms[i][0]) for i in range(len(ads))]
            best = max(range(len(ads)), key=gains.__getitem__)
            if gains[best] <= 0:
                break
            spend[best] += STEP
        rows = []
        for a, s, (curve, alpha, beta) in zip(ads, spend, terms):
            ps = [self.rng.betavariate(alpha, beta) for _ in range(draws)] if s else []
            p_profit = sum(self.value(s, p, curve, False) > 0 for p in ps) / len(ps) if ps else 0.0
            rows.append(dict(ad=a.name, spend=s, p_profit=p_profit,
                             exp_profit=self.value(s, alpha / (alpha + beta), curve, False),
                             exp_new_reach=self.impressions(s, *curve[:2]) * curve[3]))
        return rows


# ---- simulation: a hidden "true" market the planner never sees -------------------------
WORLD = [  # name, conversion per impression, CPM zl, order value zl, new-reach share, saturation zl
    ("A bestseller", 0.0012, 18, 160, 0.70, 120),
    ("B cheap reach", 0.0006, 12, 150, 0.85, 200),
    ("C premium", 0.0015, 30, 220, 0.50, 60),
    ("D weak", 0.0001, 20, 140, 0.60, 150),
    ("E steady", 0.0009, 15, 180, 0.75, 100),
]


def poisson(rng, lam):
    if lam > 30:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    k, p, limit = 0, 1.0, math.exp(-lam)
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def serve(rng, world_ad, spend):
    _, p, cpm, aov, rr, sat = world_ad
    imp = round(1000 * spend / cpm / (1 + spend / sat) * rng.uniform(0.85, 1.15))
    buys = poisson(rng, imp * p)
    revenue = sum(aov * rng.uniform(0.6, 1.4) for _ in range(buys))
    return imp, round(imp * rr), buys, revenue


def simulate(strategy, days=30, budget=300.0, margin=0.4, reach_value=0.0, seed=1):
    rng = random.Random(seed)
    planner = Planner(margin, reach_value, saturation=budget / 2, rng=random.Random(seed + 1))
    ads = [Ad(w[0]) for w in WORLD]
    profit = reach = 0.0
    for day in range(days):
        if strategy == "equal":
            split = [budget / len(ads)] * len(ads)
        else:  # first week: every ad keeps 15 zl a day to learn from
            floor = 15.0 if day < 7 else 0.0
            split = [r["spend"] for r in planner.plan(ads, budget, draws=0, floor=floor)]
        for a, w, s in zip(ads, WORLD, split):
            if s <= 0:
                continue
            imp, r, buys, rev = serve(rng, w, s)
            a.add(s, imp, r, buys, rev)
            profit += rev * margin - s
            reach += r
    return profit, reach, ads


def cmd_simulate(o):
    print(f"{o.days} days, budget {o.budget:.0f} zl/day, margin {o.margin:.0%}, "
          f"reach value {o.reach_value:g} zl per 1000 new people\n")
    print(f"{'strategy':28} {'profit zl':>10} {'new reach':>10} {'spent zl':>9}")
    runs = [("equal split", "equal", 0.0), ("Thompson, profit only", "ts", 0.0),
            (f"Thompson, reach {o.reach_value:g} zl/1000", "ts", o.reach_value)]
    seeds = range(o.seed, o.seed + o.runs)
    for label, strat, rv in runs:
        res = [simulate(strat, o.days, o.budget, o.margin, rv, s) for s in seeds]
        profit = sum(r[0] for r in res) / len(res); reach = sum(r[1] for r in res) / len(res)
        spent = sum(sum(a.spend for a in r[2]) for r in res) / len(res)
        print(f"{label:28} {profit:10.0f} {reach:10.0f} {spent:9.0f}")
    print(f"(average of {o.runs} simulated months)")
    ads = res[0][2]
    print("\nspend per ad, one month (last strategy):")
    for a in ads:
        print(f"  {a.name:14} {a.spend:7.0f} zl  {a.purchases:4d} orders")


def cmd_plan(o):
    with open(o.csv, newline="", encoding="utf-8-sig") as f:
        ads = [Ad(r["ad"], float(r["spend"]), int(r["impressions"]), int(r["reach"]),
                  int(r["purchases"]), float(r["revenue"])) for r in csv.DictReader(f)]
    days = max(1, o.window_days)
    if not ads:
        sys.exit(f"{o.csv}: no ad rows")
    rows = Planner(o.margin, o.reach_value, window_sat(ads, days), window_days=days).plan(ads, o.budget)
    print(f"{'ad':20} {'budget zl':>9} {'P(profit)':>9} {'exp profit':>10} {'new reach':>9}")
    for r in rows:
        print(f"{r['ad'][:20]:20} {r['spend']:9.0f} {r['p_profit']:9.0%} "
              f"{r['exp_profit']:10.0f} {r['exp_new_reach']:9.0f}")
    print(f"total {sum(r['spend'] for r in rows):.0f} of {o.budget:.0f} zl")


def cmd_check(_):
    seeds = range(1, 9)
    eq = [simulate("equal", seed=s)[0] for s in seeds]
    ts = [simulate("ts", seed=s) for s in seeds]
    tr = [simulate("ts", reach_value=15, seed=s) for s in seeds]
    assert sum(t[0] for t in ts) > sum(eq), "Thompson should beat the equal split on profit"
    assert sum(t[1] for t in tr) > sum(t[1] for t in ts), "reach value should buy more reach"
    ads = simulate("ts", seed=1)[2]
    assert ads[3].spend < ads[0].spend, "the weak ad should get less money than the bestseller"
    # plan from window totals: the curve must give back the observed daily impressions
    pl = Planner(saturation=200.0, window_days=14)
    a = Ad("x", 1400, 70000, 48000, 52, 8300)
    (k, sat, _, _), _, _ = pl._ad_terms(a, pl._pooled([a]))
    assert abs(pl.impressions(100, k, sat) - 5000) < 1, "window totals: k ignores saturation"
    assert pl.plan([], 300) == [], "no ads: empty plan, no crash"
    # a new ad with 0 spend borrows the pooled k: it must get the same correction
    new = Ad("new")
    (k2, _, _, _), _, _ = pl._ad_terms(new, pl._pooled([a, new]))
    assert abs(k2 - k) < 1e-6, "0-spend ad: pooled k must equal the only running ad's k"
    # very unequal ads with the same true k: a new ad must borrow exactly that k
    pl2 = Planner(saturation=20.0, window_days=14)
    uneven = [Ad(str(d), d * 14, round(pl2.impressions(d, 300, 20) * 14)) for d in (100, 1, 1, 1)]
    assert abs(pl2._pooled(uneven + [new])[1] - 300) < 1, "pooled k wrong when ads spend unequally"
    assert window_sat([a, new, new], 14) == window_sat([a], 14) == 200, "0-spend ads dilute saturation"
    assert window_sat([new], 14) == window_sat([], 14) == STEP, "no spend: smallest saturation"
    assert pl.plan([new], 300)[0]["spend"] >= 0, "only 0-spend ads: no crash"
    print("check ok: profit", round(sum(t[0] for t in ts) / len(ts)), "vs equal",
          round(sum(eq) / len(eq)), "| reach", round(sum(t[1] for t in tr) / len(tr)),
          "vs", round(sum(t[1] for t in ts) / len(ts)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("simulate", "plan"):
        p = sub.add_parser(name)
        p.add_argument("--budget", type=float, default=300.0)
        p.add_argument("--margin", type=float, default=0.4)
        p.add_argument("--reach-value", type=float, default=15.0)
    sub.choices["simulate"].add_argument("--days", type=int, default=30)
    sub.choices["simulate"].add_argument("--seed", type=int, default=1)
    sub.choices["simulate"].add_argument("--runs", type=int, default=8)
    sub.choices["plan"].add_argument("csv")
    sub.choices["plan"].add_argument("--window-days", type=int, default=14)
    sub.add_parser("check")
    o = ap.parse_args(argv)
    {"simulate": cmd_simulate, "plan": cmd_plan, "check": cmd_check}[o.cmd](o)


if __name__ == "__main__":
    main()
