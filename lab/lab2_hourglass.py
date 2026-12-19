"""
실습 2 : C3D8R 의 Hourglass (강의자료 p.29)

(a) 1점 감차적분 요소는 '변형률 0 인데 변형되는' 모드(zero-energy mode)를 가진다.
    -> 경계조건을 준 뒤 강성행렬 고유값 중 0 인 것 = hourglass 모드 수
(b) 인공 hourglass 강성을 넣고, 두께 방향 요소 수(ny)를 바꾸며
    인공에너지 / 내부에너지 (Abaqus 의 ALLAE / ALLIE) 를 계산한다.
"""
import numpy as np
import matplotlib.pyplot as plt
from fem2d import plane_stress_D, rect_mesh, assemble, solve, edge_load, q4_reduced

L, H, E, NU, P = 10.0, 1.0, 1.0e5, 0.3, 1.0
D = plane_stress_D(E, NU)


def clamped_free(m):
    x = m.nodes[:, 0]
    left = np.where(np.isclose(x, 0))[0]
    fixed = np.concatenate([2 * left, 2 * left + 1])
    return np.setdiff1d(np.arange(m.ndof), fixed)


# ---------------------------------------------------------------- (a) zero-energy modes
print("(a) 경계조건 없는 강성행렬의 '0 고유값' 개수 (강체모드 3개 포함)")
for etype in ["Q4", "Q4R"]:
    for nx, ny in [(1, 1), (8, 2)]:
        m = rect_mesh(1.0 * nx, 1.0 * ny, nx, ny, etype)
        K, _ = assemble(m, D)
        ev = np.linalg.eigvalsh(K.toarray())
        nzero = int(np.sum(ev < 1e-8 * ev.max()))
        print(f"   {etype:4s} {nx}x{ny}: zero modes = {nzero}  -> 강체 3 + hourglass {nzero-3}")

# 요소 1개의 hourglass 모드 모양
m1 = rect_mesh(1.0, 1.0, 1, 1, "Q4R")
e1 = m1.elems[0]
hgmode = np.zeros(m1.ndof)
hgmode[2 * e1] = 0.25 * np.array([1, -1, 1, -1])   # u_x = h = (+,-,+,-) : 요소 절점 순서 기준
# ---------------------------------------------------------------- (b) ALLAE / ALLIE
print("\n(b) 인공 hourglass 강성 포함, 두께방향 요소 수에 따른 결과 (기준 0.04024)")
ref = 0.04024
print(f"   {'ny':>3} | {'tip/ref':>8} | {'ALLAE/ALLIE':>11}")
rows, shapes = [], {}
for ny in [1, 2, 4, 8]:
    m = rect_mesh(L, H, 10 * ny, ny, "Q4R")
    K, Khg = assemble(m, D, hg=0.005)
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    left = np.where(np.isclose(x, 0))[0]
    right = np.where(np.isclose(x, L))[0]; right = right[np.argsort(y[right])]
    F = edge_load(m, right, (0, -P / H))
    u = solve(K, F, np.concatenate([2 * left, 2 * left + 1]))
    # 요소별 hourglass 에너지 합
    E_hg = 0.0
    for e, kh in zip(m.elems, Khg):
        ue = np.ravel(np.column_stack([u[2 * e], u[2 * e + 1]]))
        E_hg += 0.5 * ue @ kh @ ue
    E_int = 0.5 * u @ (K @ u)
    tip = -u[2 * right + 1].mean()
    rows.append((ny, tip / ref, E_hg / E_int))
    shapes[ny] = (m, u)
    flag = "  <-- 5% 초과: 결과 신뢰 불가" if E_hg / E_int > 0.05 else ""
    print(f"   {ny:>3} | {tip/ref*100:7.1f}% | {E_hg/E_int*100:10.2f}%{flag}")

# ---------------------------------------------------------------- 그림
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2), gridspec_kw=dict(width_ratios=[1, 2.4, 2.4]))
ax = axs[0]
for scale, st in [(0, "k--"), (1, "r-")]:
    xy = m1.nodes + scale * hgmode.reshape(-1, 2)
    p = xy[list(e1) + [e1[0]]]; ax.plot(p[:, 0], p[:, 1], st, lw=1.5)
ax.plot(0.5, 0.5, "bo"); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("1 element hourglass mode\n(centre point sees zero strain)", fontsize=9)
for ax, ny in zip(axs[1:], [1, 4]):
    m, u = shapes[ny]
    sc = 1.0 / np.abs(u[1::2]).max()
    xy = m.nodes + sc * u.reshape(-1, 2)
    for e in m.elems:
        p = xy[list(e) + [e[0]]]; ax.plot(p[:, 0], p[:, 1], "b-", lw=0.7)
    r = [x for x in rows if x[0] == ny][0]
    ax.set_title(f"C3D8R-like, {ny} element(s) through thickness\n"
                 f"tip/ref = {r[1]*100:.0f}%,  ALLAE/ALLIE = {r[2]*100:.1f}%", fontsize=9)
    ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout(); fig.savefig("fig2_hourglass.png", dpi=150)
print("\n그림 저장: fig2_hourglass.png")
