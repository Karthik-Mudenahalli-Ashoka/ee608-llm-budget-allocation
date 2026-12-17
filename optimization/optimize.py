# EE 608 project: which method should solve which problems, under a token budget
# run with: python3 optimize.py   (needs results.jsonl in the same folder)
import json
import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt

rows = [json.loads(line) for line in open("../results/results.jsonl")]
methods = ["skip", "single", "vote", "targeted"]
groups = ["easy", "medium", "hard"]

def group_of(d):
    if d <= 2:
        return "easy"
    if d <= 3.5:
        return "medium"
    return "hard"

def estimate(data, stuck_cost=None):
    # a = accuracy, c = cost in thousands of weighted tokens, n = share of problems
    a = np.zeros((3, 4))
    c = np.zeros((3, 4))
    n = np.zeros(3)
    for g in range(3):
        for j in range(1, 4):
            r = [x for x in data if x["arm"] == methods[j] and group_of(x["difficulty"]) == groups[g]]
            costs = []
            for x in r:
                if "inference_error" not in x:
                    costs.append(sum(k["output_tokens"] * k["weight"] for k in x["calls"]) / 1000)
                elif stuck_cost is not None:
                    costs.append(stuck_cost)
            a[g, j] = np.mean([x["correct"] for x in r])
            # in a small test split every run of a method can be stuck, then there is no cost to average
            c[g, j] = np.mean(costs) if costs else 0
            n[g] = len(r)
    return a, c, n / n.sum()

def solve_cvxpy(a, c, n, b):
    x = cp.Variable((3, 4), nonneg=True)
    w = n[:, None]
    budget = cp.sum(cp.multiply(w * c, x)) <= b
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(w * a, x))), [budget, cp.sum(x, axis=1) == 1])
    prob.solve()
    return prob.value, x.value, float(budget.dual_value)

def solve_subgradient(a, c, n, b, step, iters=2000):
    lam = 0
    best = np.inf
    history = []
    for k in range(1, iters + 1):
        score = a - lam * c
        choice = score.argmax(axis=1)
        value = lam * b + np.sum(n * score.max(axis=1))
        best = min(best, value)
        history.append(best)
        grad = b - np.sum(n * c[np.arange(3), choice])
        lam = max(0, lam - step / np.sqrt(k) * grad)
    return best, history

a, c, n = estimate(rows)
print("accuracy and cost (thousand weighted tokens) per group")
for g in range(3):
    for j in range(1, 4):
        print(f"  {groups[g]:7s} {methods[j]:9s} acc {a[g,j]:.3f}  cost {c[g,j]:6.2f}")

b = 2.5
opt, x, price = solve_cvxpy(a, c, n, b)
print(f"\nbudget {b}k per problem: CVXPY accuracy {opt:.4f}, shadow price {price:.4f}")
for g in range(3):
    print(" ", groups[g], {methods[j]: round(float(x[g, j]), 2) for j in range(4) if x[g, j] > 0.005})

plt.figure(figsize=(7, 4.5))
for step, style in zip([0.0003, 0.001, 0.003, 0.01], ["-", "--", "-.", ":"]):
    best, h = solve_subgradient(a, c, n, b, step)
    print(f"subgradient step {step}: {best:.5f}  gap {best - opt:.2e}")
    plt.loglog(np.maximum(np.array(h) - opt, 1e-9), style, color="black", label=f"step {step}")
plt.xlabel("iteration")
plt.ylabel("best dual value - CVXPY optimum")
plt.title("Convergence of dual subgradient method")
plt.legend()
plt.tight_layout()
plt.savefig("fig1_convergence.png", dpi=200)

budgets = np.linspace(0, 9, 91)
plt.figure(figsize=(7, 4.5))
plt.plot(budgets, [100 * solve_cvxpy(a, c, n, t)[0] for t in budgets], color="black", label="optimal allocation")
for j, m in zip([1, 2, 3], ["o", "s", "^"]):
    plt.plot(np.sum(n * c[:, j]), 100 * np.sum(n * a[:, j]), m, color="black", markerfacecolor="white", markersize=8, linestyle="", label=f"always {methods[j]}")
plt.xlabel("average budget per problem (thousand weighted tokens)")
plt.ylabel("accuracy (%)")
plt.title("Accuracy vs budget")
plt.legend()
plt.tight_layout()
plt.savefig("fig2_budget.png", dpi=200)

fig, ax = plt.subplots(3, 1, figsize=(7, 6.5), sharex=True)
xs = np.array([solve_cvxpy(a, c, n, t)[1] for t in budgets])
for g in range(3):
    for j, style in enumerate([":", "--", "-.", "-"]):
        ax[g].plot(budgets, xs[:, g, j], style, color="black", label=methods[j])
    ax[g].set_ylabel(groups[g])
ax[0].legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02))
ax[2].set_xlabel("average budget per problem (thousand weighted tokens)")
plt.tight_layout()
plt.savefig("fig3_allocation.png", dpi=200)

print("\nif every stuck problem is charged the full 25.2k budget:")
a2, c2, n2 = estimate(rows, stuck_cost=25.2)
for j in range(1, 4):
    print(f"  always {methods[j]:9s} acc {np.sum(n2*a2[:,j]):.3f}  cost {np.sum(n2*c2[:,j]):6.2f}")
o2, x2, _ = solve_cvxpy(a2, c2, n2, b)
print(f"  optimal at {b}k: {o2:.4f}")

# 70/30 test: pick the allocation on 70% of problems, score it on the other 30%
by_group = {g: sorted({r["id"] for r in rows if group_of(r["difficulty"]) == g}) for g in groups}
rng = np.random.default_rng(0)
acc, cost = [], []
for t in range(200):
    train = set()
    for ids in by_group.values():
        train.update(rng.permutation(ids)[:round(0.7 * len(ids))])
    atr, ctr, ntr = estimate([r for r in rows if r["id"] in train])
    ate, cte, nte = estimate([r for r in rows if r["id"] not in train])
    xt = solve_cvxpy(atr, ctr, ntr, b)[1]
    acc.append(np.sum(nte[:, None] * ate * xt))
    cost.append(np.sum(nte[:, None] * cte * xt))
print(f"\n70/30 split, 200 repeats: test accuracy {np.mean(acc):.3f} +- {np.std(acc):.3f}, test cost {np.mean(cost):.2f}k (budget {b}k)")
