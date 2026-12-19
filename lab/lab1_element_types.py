"""
실습 1 : Hex vs Tet, 1차 vs 2차  (강의자료 p.5~6, p.28~29)

외팔보 (L=10, h=1) 끝단에 전단하중 P=1.
같은 '칸 수(nx x ny)'로 요소 종류만 바꿔 끝단 처짐을 비교한다.
기준값 = 매우 조밀한 T6(2차 삼각형) 해.

질문: "Tet이 나쁜가, 1차 Tet이 나쁜가?"
"""
import numpy as np
import matplotlib.pyplot as plt
from fem2d import ELEMENTS, plane_stress_D, rect_mesh, assemble, solve, edge_load

L, H, E, NU, P = 10.0, 1.0, 1.0e5, 0.3, 1.0
D = plane_stress_D(E, NU)


def cantilever(etype, nx, ny, **kw):
    m = rect_mesh(L, H, nx, ny, etype)
    K, _ = assemble(m, D, **kw)
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    left = np.where(np.isclose(x, 0))[0]
    right = np.where(np.isclose(x, L))[0]
    right = right[np.argsort(y[right])]
    F = edge_load(m, right, (0.0, -P / H))           # 끝단 전단 traction
    u = solve(K, F, np.concatenate([2 * left, 2 * left + 1]))
    tip = -u[2 * right + 1].mean()
    return tip, m.ndof


if __name__ == "__main__":
    ref, _ = cantilever("T6", 160, 16)
    I = H**3 / 12; G = E / (2 * (1 + NU))
    beam = P * L**3 / (3 * E * I) + P * L / (5 / 6 * G * H)
    print(f"기준 처짐 (조밀 T6)          = {ref:.5f}")
    print(f"보 이론 (Timoshenko, 참고)   = {beam:.5f}\n")

    meshes = [(4, 1), (8, 1), (10, 2), (20, 2), (40, 4), (80, 8)]
    kinds = ["T3", "Q4", "T6", "Q6"]
    print(f"{'mesh':>8} | " + " | ".join(f"{k:>14}" for k in kinds))
    print("-" * 75)
    res = {k: [] for k in kinds}
    for nx, ny in meshes:
        row = []
        for k in kinds:
            d, ndof = cantilever(k, nx, ny)
            res[k].append((ndof, d / ref))
            row.append(f"{d/ref*100:6.1f}% ({ndof:5d})")
        print(f"{nx:>3}x{ny:<4} | " + " | ".join(row))
    print("\n표 값 = 정답 대비 처짐 비율 (괄호: 자유도 수).  100% 미만 = 너무 딱딱함")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {"T3": "o-", "Q4": "s-", "T6": "^-", "Q6": "D-"}
    for k in kinds:
        nd, r = np.array(res[k]).T
        ax.semilogx(nd, 100 * r, styles[k], label=ELEMENTS[k]["label"])
    ax.axhline(100, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Degrees of freedom (log)")
    ax.set_ylabel("Tip deflection / reference  [%]")
    ax.set_title("Cantilever bending: same mesh, different element")
    ax.set_ylim(0, 110); ax.grid(alpha=0.3); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig("fig1_element_types.png", dpi=150)
    print("\n그림 저장: fig1_element_types.png")
