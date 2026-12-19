"""
실습 3 : 요소가 찌그러지면? + Mesh > Verify  (강의자료 p.25~26, p.29)

순수굽힘 보 (L=10, h=2), 요소 2개(2x1).  가운데 경계를 e 만큼 기울여 사다리꼴로 만든다.
    e=0 : 직사각형 요소 2개
    e>0 : 위 절점 +e, 아래 절점 -e  -> 사다리꼴(꼭짓점각이 90도에서 벗어남)

각 e 마다
  - Verify 지표 : aspect ratio, 최소/최대 꼭짓점각, 기준(45~135도) 위반 여부
  - 끝단 처짐 / 정확해 (순수굽힘 정해 = M L^2 / 2EI)
"""
import numpy as np
import matplotlib.pyplot as plt
from fem2d import (ELEMENTS, plane_stress_D, rect_mesh, assemble, solve, verify_quads)

L, H, E, NU, M = 10.0, 2.0, 1.0e5, 0.3, 100.0
D = plane_stress_D(E, NU)
I = H**3 / 12
EXACT = M * L**2 / (2 * E * I)


def bending_load(m, right_sorted):
    """끝단에 선형분포 굽힘응력 sigma = -M*(y-H/2)/I ... 를 수치적분으로 일관하중화"""
    F = np.zeros(m.ndof)
    order = ELEMENTS[m.etype]["order"]
    ids = list(right_sorted)
    gp, gw = np.polynomial.legendre.leggauss(4)
    for k in range(0, len(ids) - 1, order):
        seg = ids[k:k + order + 1]
        y0, y1 = m.nodes[seg[0], 1], m.nodes[seg[-1], 1]
        for s, w in zip(gp, gw):
            y = 0.5 * (y0 + y1) + 0.5 * (y1 - y0) * s
            tx = M * (y - H / 2) / I          # 윗면 인장 -> 아래로 휨 아님, 부호만 일관되면 됨
            if order == 1:
                N = [(1 - s) / 2, (1 + s) / 2]
            else:
                N = [s * (s - 1) / 2, 1 - s**2, s * (s + 1) / 2]
            for n_, Ni in zip(seg, N):
                F[2 * n_] += tx * Ni * w * 0.5 * (y1 - y0)
    return F


def run(etype, e):
    def distort(x, y):
        if np.isclose(x, L / 2):
            return (x + e * (2 * y / H - 1), y)     # 위 +e, 아래 -e
        return (x, y)
    m = rect_mesh(L, H, 2, 1, etype, distort=distort)
    K, _ = assemble(m, D)
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    left = np.where(np.isclose(x, 0))[0]
    right = np.where(np.isclose(x, L))[0]; right = right[np.argsort(y[right])]
    fixed = list(2 * left) + [2 * left[np.argmin(y[left])] + 1]   # 왼쪽 ux=0, 왼쪽아래 uy=0
    u = solve(K, bending_load(m, right), fixed)
    return np.abs(u[2 * right + 1].mean()) / EXACT, m


if __name__ == "__main__":
    es = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
    kinds = ["Q4", "Q6", "T6"]
    print(f"{'e':>4} | {'AR':>5} {'minAng':>7} {'maxAng':>7} {'Verify':>8} | " +
          " | ".join(f"{k:>6}" for k in kinds))
    print("-" * 70)
    table, meshes = [], {}
    for e in es:
        rq, mq = run("Q4", e)
        v = verify_quads(mq)
        r = [run(k, e)[0] for k in kinds]
        meshes[e] = mq
        table.append([e] + r)
        status = "OK" if v["n_bad"] == 0 else f"{v['n_bad']} WARN"
        print(f"{e:4.1f} | {v['worst_AR']:5.2f} {v['min_angle']:7.1f} {v['max_angle']:7.1f} "
              f"{status:>8} | " + " | ".join(f"{x*100:5.1f}%" for x in r))
    print(f"\n정확해 처짐 = {EXACT:.5f}  (표 값 = 정확해 대비 %)")

    t = np.array(table)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for k, col, st in zip(kinds, [1, 2, 3], ["s-", "D-", "^-"]):
        axs[0].plot(t[:, 0], 100 * t[:, col], st, label=ELEMENTS[k]["label"])
    axs[0].axhline(100, color="k", lw=0.8, ls="--")
    axs[0].axvspan(1.0, 4.2, color="orange", alpha=0.12, label="Verify: angle out of 45-135 deg")
    axs[0].set_xlabel("distortion e"); axs[0].set_ylabel("tip deflection / exact [%]")
    axs[0].set_title("Pure bending, 2 elements"); axs[0].legend(fontsize=8); axs[0].grid(alpha=.3)
    for e, dy in zip([0.0, 2.0, 4.0], [0, -3, -6]):
        m = meshes[e]
        for el in m.elems:
            p = m.nodes[list(el) + [el[0]]]
            axs[1].plot(p[:, 0], p[:, 1] + dy, "b-")
        axs[1].text(10.4, dy + 0.8, f"e={e}")
    axs[1].set_aspect("equal"); axs[1].axis("off"); axs[1].set_title("Meshes")
    fig.tight_layout(); fig.savefig("fig3_distortion.png", dpi=150)
    print("그림 저장: fig3_distortion.png")
