"""
실습 4 : Partition -> Structured(초록) mesh -> Seed / Bias 수렴성  (강의자료 p.14~24, p.27)

원공(구멍) 판의 1/4 모델 (대칭).  판 크기 10 x 10, 구멍 반지름 R = 1, x 방향 인장 sigma0 = 1.
이론 응력집중계수 (무한판, Kirsch) Kt = 3.0  (구멍 위쪽 (0, R) 점의 sigma_xx).

1) 1/4 판은 경계가 5개(구멍 호, 아래, 오른쪽, 위, 왼쪽)  -> 4변 매핑 불가 = '주황/노랑'
   45도 대각선으로 Partition 하면 4변 영역 2개 -> 둘 다 매핑 가능 = '초록(Structured)'
2) Seed 개수와 Bias(구멍 쪽으로 점점 조밀하게)를 바꾸며 Kt 수렴 확인
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from fem2d import Mesh, plane_stress_D, assemble, solve, nodal_stress, verify_quads

W, R, E, NU, S0 = 10.0, 1.0, 1.0e5, 0.3, 1.0
D = plane_stress_D(E, NU)


def grading(n, bias):
    """0~1 을 n 칸으로 나눈 점. bias = 마지막 칸 / 첫 칸 (Abaqus Edge seed 의 Bias ratio)"""
    if np.isclose(bias, 1):
        return np.linspace(0, 1, n + 1)
    q = bias ** (1 / (n - 1))
    h = q ** np.arange(n); s = np.concatenate([[0], np.cumsum(h)])
    return s / s[-1]


def block(theta0, theta1, outer, n_arc, n_rad, bias):
    """4변 영역 1개를 매핑(transfinite)으로 구조격자화.
    안쪽 변 = 구멍 호(theta0~theta1), 바깥 변 = outer(s) 직선, 옆 변 = 직선."""
    s = np.linspace(0, 1, n_arc + 1)
    r = grading(n_rad, bias)
    th = theta0 + (theta1 - theta0) * s
    inner = np.column_stack([R * np.cos(th), R * np.sin(th)])
    out = np.array([outer(si) for si in s])
    P = (1 - r)[:, None, None] * inner[None] + r[:, None, None] * out[None]   # (n_rad+1, n_arc+1, 2)
    return P


def plate_mesh(n_arc, n_rad, bias):
    # Partition 대각선 : 구멍의 45도 점  ->  판 모서리 (W, W)
    A = block(0, np.pi / 4, lambda s: (W, s * W), n_arc, n_rad, bias)                 # 아래 블록
    B = block(np.pi / 4, np.pi / 2, lambda s: (W - s * W, W), n_arc, n_rad, bias)     # 위 블록
    nodes, elems, key2id = [], [], {}

    def nid(p):
        k = (round(p[0], 9), round(p[1], 9))          # 대각선 위 중복 절점 병합
        if k not in key2id:
            key2id[k] = len(nodes); nodes.append(p)
        return key2id[k]

    for P in (A, B):
        ids = np.array([[nid(P[j, i]) for i in range(P.shape[1])] for j in range(P.shape[0])])
        for j in range(P.shape[0] - 1):
            for i in range(P.shape[1] - 1):
                # 반시계 방향 : (r,s) -> (r,s+1)... 를 반시계로 맞춤
                elems.append([ids[j, i], ids[j + 1, i], ids[j + 1, i + 1], ids[j, i + 1]])
    m = Mesh(np.array(nodes), elems, "Q6")
    # 요소 방향(면적 부호) 확인 후 시계방향이면 뒤집기
    for k, e in enumerate(m.elems):
        X = m.nodes[e]
        a = 0.5 * np.sum(X[:, 0] * np.roll(X[:, 1], -1) - np.roll(X[:, 0], -1) * X[:, 1])
        if a < 0:
            m.elems[k] = e[::-1]
    return m


def solve_plate(n_arc, n_rad, bias):
    m = plate_mesh(n_arc, n_rad, bias)
    K, extras = assemble(m, D)
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    tol = 1e-9
    fixed = list(2 * np.where(np.abs(x) < tol)[0]) + list(2 * np.where(np.abs(y) < tol)[0] + 1)
    right = np.where(np.abs(x - W) < tol)[0]; right = right[np.argsort(y[right])]
    F = np.zeros(m.ndof)
    for a, b in zip(right[:-1], right[1:]):
        h = y[b] - y[a]; F[2 * a] += S0 * h / 2; F[2 * b] += S0 * h / 2
    u = solve(K, F, fixed)
    S = nodal_stress(m, u, D, extras)
    top = np.argmin((x - 0) ** 2 + (y - R) ** 2)
    return S[top, 0] / S0, m, S


def draw_regions(ax, partitioned):
    th = np.linspace(0, np.pi / 2, 40)
    arc = np.column_stack([R * np.cos(th), R * np.sin(th)])
    if not partitioned:
        poly = np.vstack([[[W, 0], [W, W], [0, W]], arc[::-1]])
        ax.add_patch(Polygon(poly, fc="#f28a1c", ec="k"))
        ax.set_title("Before partition: 5 edges\n-> cannot map (orange/yellow)", fontsize=9)
    else:
        th1 = np.linspace(0, np.pi / 4, 20); th2 = np.linspace(np.pi / 4, np.pi / 2, 20)
        a1 = np.column_stack([R * np.cos(th1), R * np.sin(th1)])
        a2 = np.column_stack([R * np.cos(th2), R * np.sin(th2)])
        ax.add_patch(Polygon(np.vstack([[[W, 0], [W, W]], a1[::-1]]), fc="#3cb44b", ec="k"))
        ax.add_patch(Polygon(np.vstack([[[W, W], [0, W]], a2[::-1]]), fc="#5fd36b", ec="k"))
        ax.set_title("After partition (45 deg line): 2 x 4-sided\n-> Structured (green)", fontsize=9)
    ax.set_xlim(-0.3, W + 0.3); ax.set_ylim(-0.3, W + 0.3); ax.set_aspect("equal"); ax.axis("off")


if __name__ == "__main__":
    print("Seed(호 방향 칸수/블록) x 반경방향 칸수, Bias  ->  Kt (구멍 위 sigma_xx / sigma0)")
    print(f"{'n_arc':>5} {'n_rad':>5} {'bias':>5} | {'DOF':>6} | {'Kt':>6} | Verify(AR<=10, 45~135deg)")
    print("-" * 70)
    study = {}
    for bias in [1.0, 8.0]:
        study[bias] = []
        for n in [2, 4, 8, 16, 32]:
            kt, m, _ = solve_plate(n, 2 * n, bias)
            v = verify_quads(m)
            study[bias].append((m.ndof, kt))
            print(f"{n:>5} {2*n:>5} {bias:>5.1f} | {m.ndof:>6} | {kt:6.3f} | "
                  f"{v['n_bad']:>3}/{v['n']} 위반, 최악 AR={v['worst_AR']:.1f}, 각 {v['min_angle']:.0f}~{v['max_angle']:.0f}")
    kt_ref, _, _ = solve_plate(64, 128, 8.0)
    print(f"\n수렴값(64x128, bias 8) Kt = {kt_ref:.3f}   (무한판 이론 3.0, 유한폭 효과로 약간 큼)")

    # ---------------- 그림
    fig = plt.figure(figsize=(13, 7.5))
    ax = fig.add_subplot(2, 3, 1); draw_regions(ax, False)
    ax = fig.add_subplot(2, 3, 2); draw_regions(ax, True)
    for k, (bias, title) in enumerate([(1.0, "Seed 8, no bias"), (8.0, "Seed 8, bias 8 toward hole")]):
        ax = fig.add_subplot(2, 3, 4 + k)
        kt, m, S = solve_plate(8, 16, bias)
        ax.tripcolor(m.nodes[:, 0], m.nodes[:, 1],
                     np.vstack([[e[0], e[1], e[2]] for e in m.elems] + [[e[0], e[2], e[3]] for e in m.elems]),
                     S[:, 0], shading="gouraud", cmap="jet", vmin=0, vmax=3.1)
        for e in m.elems:
            p = m.nodes[list(e) + [e[0]]]; ax.plot(p[:, 0], p[:, 1], "k-", lw=0.3)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"{title}:  Kt = {kt:.2f}", fontsize=9)
    ax = fig.add_subplot(1, 3, 3)
    for bias, st in [(1.0, "o-"), (8.0, "s-")]:
        d, kt = np.array(study[bias]).T
        ax.semilogx(d, kt, st, label=f"bias = {bias:g}")
    ax.axhline(kt_ref, color="k", ls="--", lw=0.8, label=f"converged {kt_ref:.3f}")
    ax.set_xlabel("DOF (log)"); ax.set_ylabel("Kt"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Mesh convergence (seed study)")
    fig.tight_layout(); fig.savefig("fig4_partition_seed.png", dpi=150)
    print("그림 저장: fig4_partition_seed.png")
