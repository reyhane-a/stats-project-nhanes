import math
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

DATA_DIR = "data/raw"
FILES = ["DEMO_L", "DPQ_L", "SMQ_L"]
os.makedirs("figures", exist_ok=True)
pd.set_option("display.width", 200)
ALPHA = 0.05

# ======================================================
# آماده‌سازی داده (همان منطق فاز ۱ و ۲)
# ======================================================
raw = {}
for f in FILES:
    df = pd.read_sas(f"{DATA_DIR}/{f}.xpt", format="xport")
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-10, 0)
    raw[f] = df

m = raw["DEMO_L"].copy()
for f in FILES[1:]:
    m = m.merge(raw[f], on="SEQN", how="left", validate="1:1")

phq_items = [f"DPQ0{i}0" for i in range(1, 10)]
m["phq9"] = m[phq_items].replace({7: np.nan, 9: np.nan}).sum(axis=1, min_count=9)
s20 = m["SMQ020"].replace({7: np.nan, 9: np.nan})
s40 = m["SMQ040"].replace({7: np.nan, 9: np.nan})
m["smoke"] = np.select([s20 == 2, (s20 == 1) & (s40 == 3), (s20 == 1) & s40.isin([1, 2])],
                       ["never", "former", "current"], default="missing")
m["smoke"] = m["smoke"].replace("missing", np.nan)

in_dpq = m["SEQN"].isin(raw["DPQ_L"]["SEQN"])
m["dom"] = (m["RIDAGEYR"] >= 20) & in_dpq & m["phq9"].notna() & m["smoke"].notna()
analytic = m[m["dom"]].copy()
N = len(analytic)
y = analytic["phq9"].to_numpy()
B_ind = (analytic["phq9"] >= 10).to_numpy().astype(float)
G = analytic["smoke"].to_numpy()
yg = {g: analytic.loc[analytic["smoke"] == g, "phq9"].to_numpy() for g in ["never", "former", "current"]}
bg = {g: (yg[g] >= 10).astype(float) for g in yg}
print("Analytic sample:", N, {g: len(v) for g, v in yg.items()})

# ======================================================
# بخش ۱: پارامترها و برآوردگرها
# ======================================================
print("\n===== POINT ESTIMATES =====")
print(f"mean PHQ-9 (unweighted)   = {y.mean():.4f}")
print(f"proportion PHQ-9>=10      = {B_ind.mean():.4f}")
print(f"diff in means current-never = {yg['current'].mean() - yg['never'].mean():.4f}")

# ======================================================
# بخش ۲: توزیع نمونه‌گیری و خطای استاندارد (شبیه‌سازی)
# ======================================================
print("\n===== SAMPLING DISTRIBUTION OF THE SAMPLE MEAN =====")
rng = np.random.default_rng(2026)
mu_pop, sd_pop = y.mean(), y.std(ddof=0)
n_rep = 5000
sizes = [10, 30, 100, 400]
sim = {}
rows = []
for n in sizes:
    means = np.array([y[rng.choice(N, n, replace=False)].mean() for _ in range(n_rep)])
    sim[n] = means
    fpc = math.sqrt((N - n) / (N - 1))
    rows.append({"n": n, "mean of means": means.mean(), "SD of means (simulated SE)": means.std(ddof=1),
                 "theory sigma/sqrt(n)*fpc": sd_pop / math.sqrt(n) * fpc,
                 "skewness of means": pd.Series(means).skew()})
sim_tab = pd.DataFrame(rows)
print(sim_tab.round(3).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True)
for ax, n in zip(axes.ravel(), sizes):
    means = sim[n]
    ax.hist(means, bins=np.arange(0, 12.0001, 0.125), density=True, color="steelblue", edgecolor="white")
    se_t = sd_pop / math.sqrt(n) * math.sqrt((N - n) / (N - 1))
    xs = np.linspace(0, 10, 400)
    ax.plot(xs, stats.norm.pdf(xs, mu_pop, se_t), color="crimson", lw=1.8)
    ax.axvline(mu_pop, color="black", ls="--", lw=1)
    ax.set_title(f"n = {n}  (SE = {means.std(ddof=1):.2f})", fontsize=10)
    ax.set_xlim(0, 10)
for ax in axes[1]:
    ax.set_xlabel("Sample mean of PHQ-9")
for ax in axes[:, 0]:
    ax.set_ylabel("Density")
fig.suptitle("Sampling distribution of the mean (5000 random samples)", fontsize=11)
fig.tight_layout(); fig.savefig("figures/phase3_fig1_sampling_distribution.png", dpi=200); plt.close(fig)

# ======================================================
# بخش ۳: فاصله‌ی اطمینان یک پارامتر (بدون وزن)
# ======================================================
print("\n===== CONFIDENCE INTERVALS (unweighted, treating sample as simple random) =====")
n = N
mean_y, s_y = y.mean(), y.std(ddof=1)
se_y = s_y / math.sqrt(n)
tcrit = stats.t.ppf(1 - ALPHA / 2, n - 1)
ci_mean = (mean_y - tcrit * se_y, mean_y + tcrit * se_y)
print(f"mean PHQ-9 = {mean_y:.3f}, s = {s_y:.3f}, SE = {se_y:.4f}, t* = {tcrit:.3f}, 95% CI = ({ci_mean[0]:.3f}, {ci_mean[1]:.3f})")
pB = B_ind.mean()
se_p = math.sqrt(pB * (1 - pB) / n)
z = stats.norm.ppf(1 - ALPHA / 2)
wald = (pB - z * se_p, pB + z * se_p)
den = 1 + z ** 2 / n
center = (pB + z ** 2 / (2 * n)) / den
half = z * math.sqrt(pB * (1 - pB) / n + z ** 2 / (4 * n ** 2)) / den
wilson = (center - half, center + half)
print(f"proportion B = {pB:.4f}, SE = {se_p:.4f}, Wald CI = ({wald[0]:.4f}, {wald[1]:.4f}), Wilson CI = ({wilson[0]:.4f}, {wilson[1]:.4f})")

print("\n--- coverage simulation: does the 95% t-interval cover the 'true' mean? ---")
cov_rows = []
for n_s in [30, 100]:
    hits = 0
    reps = 3000
    for _ in range(reps):
        s = y[rng.choice(N, n_s, replace=False)]
        half_s = stats.t.ppf(0.975, n_s - 1) * s.std(ddof=1) / math.sqrt(n_s)
        hits += (s.mean() - half_s <= mu_pop <= s.mean() + half_s)
    cov_rows.append({"n": n_s, "coverage": hits / reps})
print(pd.DataFrame(cov_rows).round(3).to_string(index=False))

# ======================================================
# بخش ۴: مقایسه‌ی دو گروه (فعلی در برابر هرگز)
# ======================================================
def welch(x, z_):
    nx, nz = len(x), len(z_)
    mx, mz = x.mean(), z_.mean()
    vx, vz = x.var(ddof=1), z_.var(ddof=1)
    se = math.sqrt(vx / nx + vz / nz)
    t = (mx - mz) / se
    df = (vx / nx + vz / nz) ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vz / nz) ** 2 / (nz - 1))
    p = 2 * stats.t.sf(abs(t), df)
    return {"diff": mx - mz, "se": se, "t": t, "df": df, "p": p}

def cohen_d(x, z_):
    nx, nz = len(x), len(z_)
    sp = math.sqrt(((nx - 1) * x.var(ddof=1) + (nz - 1) * z_.var(ddof=1)) / (nx + nz - 2))
    d = (x.mean() - z_.mean()) / sp
    g = d * (1 - 3 / (4 * (nx + nz) - 9))
    return d, g, sp

print("\n===== TWO-GROUP COMPARISON: current vs never =====")
wc = welch(yg["current"], yg["never"])
tc = stats.t.ppf(0.975, wc["df"])
ci_diff = (wc["diff"] - tc * wc["se"], wc["diff"] + tc * wc["se"])
print(f"diff = {wc['diff']:.3f}, SE = {wc['se']:.4f}, Welch t = {wc['t']:.3f}, df = {wc['df']:.1f}, p = {wc['p']:.3g}")
print(f"95% CI for diff = ({ci_diff[0]:.3f}, {ci_diff[1]:.3f})")
chk = stats.ttest_ind(yg["current"], yg["never"], equal_var=False)
print(f"check with scipy: t = {chk.statistic:.3f}, p = {chk.pvalue:.3g}")
d_, g_, sp_ = cohen_d(yg["current"], yg["never"])
print(f"pooled SD = {sp_:.3f}, Cohen d = {d_:.3f}, Hedges g = {g_:.3f}")

xc, nc = bg["current"].sum(), len(bg["current"])
xn, nn = bg["never"].sum(), len(bg["never"])
pc_, pn_ = xc / nc, xn / nn
rd = pc_ - pn_
se_rd = math.sqrt(pc_ * (1 - pc_) / nc + pn_ * (1 - pn_) / nn)
ci_rd = (rd - z * se_rd, rd + z * se_rd)
pp = (xc + xn) / (nc + nn)
z_stat = rd / math.sqrt(pp * (1 - pp) * (1 / nc + 1 / nn))
p_z = 2 * stats.norm.sf(abs(z_stat))
tab2 = np.array([[xc, nc - xc], [xn, nn - xn]])
chi2, p_chi, _, _ = stats.chi2_contingency(tab2, correction=False)
rr = pc_ / pn_
se_lrr = math.sqrt(1 / xc - 1 / nc + 1 / xn - 1 / nn)
ci_rr = (math.exp(math.log(rr) - z * se_lrr), math.exp(math.log(rr) + z * se_lrr))
print(f"P(B|current) = {pc_:.4f}, P(B|never) = {pn_:.4f}")
print(f"risk difference = {rd:.4f}, SE = {se_rd:.4f}, 95% CI = ({ci_rd[0]:.4f}, {ci_rd[1]:.4f})")
print(f"two-proportion z = {z_stat:.3f}, p = {p_z:.3g}; chi-square = {chi2:.3f} (z^2 = {z_stat ** 2:.3f}), p = {p_chi:.3g}")
print(f"risk ratio = {rr:.3f}, log-method 95% CI = ({ci_rr[0]:.3f}, {ci_rr[1]:.3f})")

# مقایسه‌ی کلی A و B (فاز ۲) به صورت آزمون استقلال
A_all = (analytic["smoke"] == "current").to_numpy()
B_all = B_ind.astype(bool)
tab_ab = np.array([[(A_all & B_all).sum(), (A_all & ~B_all).sum()], [(~A_all & B_all).sum(), (~A_all & ~B_all).sum()]])
chi2_ab, p_ab, _, exp_ab = stats.chi2_contingency(tab_ab, correction=False)
print(f"\nchi-square test of independence (A = current smoker vs B): chi2 = {chi2_ab:.2f}, df = 1, p = {p_ab:.3g}; min expected count = {exp_ab.min():.1f}")

# ======================================================
# بخش ۵: ANOVA یک‌طرفه‌ی سه گروه
# ======================================================
print("\n===== ONE-WAY ANOVA across never / former / current =====")
groups = [yg["never"], yg["former"], yg["current"]]
ns = np.array([len(g) for g in groups])
means = np.array([g.mean() for g in groups])
grand = y.mean()
ssb = (ns * (means - grand) ** 2).sum()
ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
dfb, dfw = 2, N - 3
msb, msw = ssb / dfb, ssw / dfw
F = msb / msw
pF = stats.f.sf(F, dfb, dfw)
eta2 = ssb / (ssb + ssw)
print(f"SSB = {ssb:.1f}, SSW = {ssw:.1f}, MSB = {msb:.2f}, MSW = {msw:.2f}")
print(f"F({dfb}, {dfw}) = {F:.2f}, p = {pF:.3g}, eta^2 = {eta2:.4f}")
chk = stats.f_oneway(*groups)
print(f"check with scipy: F = {chk.statistic:.2f}, p = {chk.pvalue:.3g}")
print("group variances:", [round(g.var(ddof=1), 2) for g in groups], "| max/min ratio =", round(max(g.var(ddof=1) for g in groups) / min(g.var(ddof=1) for g in groups), 2))
lev = stats.levene(*groups, center="median")
lev_m = stats.levene(*groups, center="mean")
print(f"Levene (Brown-Forsythe, median): W = {lev.statistic:.2f}, p = {lev.pvalue:.3g};  Levene (mean): W = {lev_m.statistic:.2f}, p = {lev_m.pvalue:.3g}")
kw = stats.kruskal(*groups)
print(f"Kruskal-Wallis (robustness check): H = {kw.statistic:.2f}, p = {kw.pvalue:.3g}")
print("group skewness:", [round(pd.Series(g).skew(), 2) for g in groups])

pairs = [("current", "never"), ("current", "former"), ("former", "never")]
alpha_b = ALPHA / 3
post = []
for a_, b_ in pairs:
    r = welch(yg[a_], yg[b_])
    tcb = stats.t.ppf(1 - alpha_b / 2, r["df"])
    d_p, g_p, _ = cohen_d(yg[a_], yg[b_])
    post.append({"pair": f"{a_} - {b_}", "diff": r["diff"], "CI_lo (98.33%)": r["diff"] - tcb * r["se"],
                 "CI_hi (98.33%)": r["diff"] + tcb * r["se"], "p raw": r["p"], "p Bonferroni": min(1, r["p"] * 3), "Cohen d": d_p})
post_tab = pd.DataFrame(post)
print(post_tab.round(4).to_string(index=False))

# ======================================================
# بخش ۶: بوت‌استرپ
# ======================================================
print("\n===== BOOTSTRAP (10000 resamples) =====")
B_boot = 10000
rngb = np.random.default_rng(7)
def boot_stat(a, b, stat, B, chunk=500):
    out = np.empty(B)
    done = 0
    while done < B:
        k = min(chunk, B - done)
        ia = rngb.integers(0, len(a), (k, len(a)))
        ib = rngb.integers(0, len(b), (k, len(b)))
        out[done:done + k] = stat(a[ia], axis=1) - stat(b[ib], axis=1)
        done += k
    return out
bd_mean = boot_stat(yg["current"], yg["never"], np.mean, B_boot)
bd_med = boot_stat(yg["current"], yg["never"], np.median, B_boot)
xc_s = rngb.binomial(nc, pc_, B_boot); xn_s = rngb.binomial(nn, pn_, B_boot)
b_rr = (xc_s / nc) / (xn_s / nn)
def pct(a):
    return np.percentile(a, [2.5, 97.5])
ci_bm, ci_bmed, ci_brr = pct(bd_mean), pct(bd_med), pct(b_rr)
print(f"diff in means: estimate {wc['diff']:.3f} | bootstrap SE {bd_mean.std(ddof=1):.4f} (Welch SE {wc['se']:.4f}) | bootstrap 95% CI ({ci_bm[0]:.3f}, {ci_bm[1]:.3f}) | Welch CI ({ci_diff[0]:.3f}, {ci_diff[1]:.3f})")
med_diff = np.median(yg["current"]) - np.median(yg["never"])
print(f"diff in medians: estimate {med_diff:.3f} | bootstrap SE {bd_med.std(ddof=1):.4f} | bootstrap 95% CI ({ci_bmed[0]:.3f}, {ci_bmed[1]:.3f}) | share of resamples with diff == estimate: {(bd_med == med_diff).mean():.2f}")
print(f"risk ratio: estimate {rr:.3f} | bootstrap 95% CI ({ci_brr[0]:.3f}, {ci_brr[1]:.3f}) | log-method CI ({ci_rr[0]:.3f}, {ci_rr[1]:.3f}) | skewness of bootstrap RR = {pd.Series(b_rr).skew():.2f}")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, data, est, ci, title, xl in [
    (axes[0], bd_mean, wc["diff"], ci_bm, "Difference in means", "current - never (PHQ-9 points)"),
    (axes[1], bd_med, med_diff, ci_bmed, "Difference in medians", "current - never (PHQ-9 points)"),
    (axes[2], b_rr, rr, ci_brr, "Risk ratio of PHQ-9 >= 10", "P(B|current) / P(B|never)")]:
    ax.hist(data, bins=40, color="steelblue", edgecolor="white")
    ax.axvline(est, color="black", lw=1.3)
    ax.axvline(ci[0], color="crimson", ls="--"); ax.axvline(ci[1], color="crimson", ls="--")
    ax.set_title(title, fontsize=10); ax.set_xlabel(xl, fontsize=9); ax.set_ylabel("Count of resamples", fontsize=9)
fig.suptitle("Bootstrap distributions (10000 resamples; dashed = 95% percentile CI)", fontsize=10)
fig.tight_layout(); fig.savefig("figures/phase3_fig3_bootstrap.png", dpi=200); plt.close(fig)

# ======================================================
# بخش ۷: برآورد جمعیتی وزن‌دار با طرح نمونه‌گیری (الف.۱ و الف.۲)
# ======================================================
print("\n===== DESIGN-BASED (weighted) ESTIMATES: Taylor linearization =====")
w_all = m["WTMEC2YR"].to_numpy(float)
strata = m["SDMVSTRA"].to_numpy()
psu = m["SDMVPSU"].to_numpy()
dsg = pd.DataFrame({"h": strata, "j": psu})
n_psu = dsg[w_all > 0].drop_duplicates().shape[0]
n_str = dsg[w_all > 0]["h"].nunique()
df_des = n_psu - n_str
print(f"strata = {n_str}, PSUs = {n_psu}, design df = {df_des}")
tdes = stats.t.ppf(0.975, df_des)

def lin_var(u):
    t = pd.DataFrame({"h": strata, "j": psu, "u": u}).groupby(["h", "j"])["u"].sum().reset_index()
    v = 0.0
    for _, g in t.groupby("h"):
        nh = len(g)
        v += nh / (nh - 1) * ((g["u"] - g["u"].mean()) ** 2).sum()
    return v

phq_full = m["phq9"].to_numpy(float)
smoke_full = m["smoke"].to_numpy()
dom_all = m["dom"].to_numpy()
doms = {g: dom_all & (smoke_full == g) for g in ["never", "former", "current"]}

def dom_mean(yv, dom):
    yv = np.where(dom, yv, 0.0)
    d = dom.astype(float)
    W = (w_all * d).sum()
    est = (w_all * d * yv).sum() / W
    u = np.where(dom, w_all * (yv - est) / W, 0.0)
    return est, u

res = {}
est_all, u_all = dom_mean(phq_full, dom_all)
se_all = math.sqrt(lin_var(u_all))
Bfull = np.where(np.isnan(phq_full), 0.0, (phq_full >= 10).astype(float))
estB, uB = dom_mean(Bfull, dom_all)
seB = math.sqrt(lin_var(uB))
print(f"weighted mean PHQ-9 = {est_all:.3f}, design SE = {se_all:.4f}, 95% CI = ({est_all - tdes * se_all:.3f}, {est_all + tdes * se_all:.3f})")
print(f"   naive unweighted SE = {se_y:.4f}; ratio design/naive = {se_all / se_y:.2f}; design effect (SE ratio^2) = {(se_all / se_y) ** 2:.2f}")
print(f"weighted proportion B = {estB:.4f}, design SE = {seB:.4f}, 95% CI = ({estB - tdes * seB:.4f}, {estB + tdes * seB:.4f})")
print(f"   naive unweighted SE = {se_p:.4f}; ratio design/naive = {seB / se_p:.2f}")

grp_rows = []
ug, ugB = {}, {}
for g in ["never", "former", "current"]:
    e, u = dom_mean(phq_full, doms[g]); eB, uBg = dom_mean(Bfull, doms[g])
    ug[g], ugB[g] = u, uBg
    s_ = math.sqrt(lin_var(u)); sB_ = math.sqrt(lin_var(uBg))
    ng = len(yg[g]); sg = yg[g].std(ddof=1) / math.sqrt(ng); tg = stats.t.ppf(0.975, ng - 1)
    grp_rows.append({"group": g, "n": ng, "mean unweighted": yg[g].mean(), "CI unw lo": yg[g].mean() - tg * sg, "CI unw hi": yg[g].mean() + tg * sg,
                     "mean weighted": e, "design SE": s_, "CI w lo": e - tdes * s_, "CI w hi": e + tdes * s_,
                     "prop B weighted": eB, "SE prop": sB_})
grp_tab = pd.DataFrame(grp_rows)
print(grp_tab.round(3).to_string(index=False))

def design_diff(ga, gb, u_dict, est_dict):
    est = est_dict[ga] - est_dict[gb]
    se = math.sqrt(lin_var(u_dict[ga] - u_dict[gb]))
    t = est / se
    p = 2 * stats.t.sf(abs(t), df_des)
    return est, se, t, p, (est - tdes * se, est + tdes * se)

est_g = {r["group"]: r["mean weighted"] for r in grp_rows}
estB_g = {r["group"]: r["prop B weighted"] for r in grp_rows}
print("\n--- weighted pairwise differences (design-based t with df = %d) ---" % df_des)
des_rows = []
for a_, b_ in pairs:
    e, s_, t, p_, ci = design_diff(a_, b_, ug, est_g)
    eB_, sB_, tB_, pB__, ciB = design_diff(a_, b_, ugB, estB_g)
    des_rows.append({"pair": f"{a_} - {b_}", "diff mean": e, "SE": s_, "t": t, "p": p_, "CI lo": ci[0], "CI hi": ci[1],
                     "diff prop B": eB_, "SE B": sB_, "p B": pB__, "CI B lo": ciB[0], "CI B hi": ciB[1]})
des_tab = pd.DataFrame(des_rows)
print(des_tab.round(4).to_string(index=False))

# شکل ۲: میانگین‌ها با فاصله‌ی اطمینان
fig, ax = plt.subplots(figsize=(7, 4.4))
xpos = np.arange(3)
for i, r in grp_tab.iterrows():
    ax.errorbar(i - 0.1, r["mean unweighted"], yerr=[[r["mean unweighted"] - r["CI unw lo"]], [r["CI unw hi"] - r["mean unweighted"]]],
                fmt="o", color="#4c72b0", capsize=4, label="Unweighted (t interval)" if i == 0 else None)
    ax.errorbar(i + 0.1, r["mean weighted"], yerr=[[r["mean weighted"] - r["CI w lo"]], [r["CI w hi"] - r["mean weighted"]]],
                fmt="s", color="#dd8452", capsize=4, label="Weighted (design-based)" if i == 0 else None)
ax.set_xticks(xpos); ax.set_xticklabels(grp_tab["group"])
ax.set_xlabel("Smoking status"); ax.set_ylabel("Mean PHQ-9 score (95% CI)")
ax.set_title("Mean PHQ-9 by smoking status with 95% CIs"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures/phase3_fig2_group_means_ci.png", dpi=200); plt.close(fig)

# شکل ۴: تفاوت‌های دوبه‌دو
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, r in post_tab.iterrows():
    ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r["CI_lo (98.33%)"]], [r["CI_hi (98.33%)"] - r["diff"]]], fmt="o", color="#4c72b0", capsize=4)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(range(3)); ax.set_yticklabels(post_tab["pair"])
ax.set_xlabel("Difference in mean PHQ-9 (points), 98.33% CI (Bonferroni)")
ax.set_title("Pairwise differences between smoking groups"); ax.invert_yaxis()
fig.tight_layout(); fig.savefig("figures/phase3_fig4_pairwise_differences.png", dpi=200); plt.close(fig)

print("\nSaved 4 figures in figures/")
