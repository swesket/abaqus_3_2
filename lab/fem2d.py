"""
fem2d.py  -  9주차 Mesh Generation 실습용 미니 2D 유한요소 코드 (평면응력)

Abaqus 3D 요소를 2D로 옮겨 놓은 '축소판'입니다.
    T3  (선형 삼각형, 3절점)        <->  C3D4   (1차 Tet)
    T6  (2차 삼각형, 6절점)         <->  C3D10  (2차 Tet)
    Q4  (선형 사각형, 2x2 완전적분)  <->  C3D8   (1차 Hex, 완전적분)
    Q4R (선형 사각형, 1점 감차적분)  <->  C3D8R  (Abaqus 기본 Hex)
    Q6  (비적합 모드 사각형, QM6)    <->  C3D8I  (Incompatible modes)

모든 요소는 같은 함수 인터페이스를 갖습니다:
    stiffness(X, D, t)  ->  (Ke, extra)
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ---------------------------------------------------------------- 재료
def plane_stress_D(E, nu):
    return E / (1 - nu**2) * np.array([[1, nu, 0],
                                       [nu, 1, 0],
                                       [0, 0, (1 - nu) / 2]])


def B_from_dNdx(dNdx):
    """dNdx: (2, n) -> B: (3, 2n)  (eps_xx, eps_yy, gamma_xy)"""
    n = dNdx.shape[1]
    B = np.zeros((3, 2 * n))
    B[0, 0::2] = dNdx[0]
    B[1, 1::2] = dNdx[1]
    B[2, 0::2] = dNdx[1]
    B[2, 1::2] = dNdx[0]
    return B


# ---------------------------------------------------------------- Q4 계열
Q4_NODES = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
G2 = 1 / np.sqrt(3)
GAUSS_2x2 = [(-G2, -G2), (G2, -G2), (G2, G2), (-G2, G2)]


def q4_dN(xi, eta):
    """dN/d(xi,eta): (2,4)"""
    return 0.25 * np.array([Q4_NODES[:, 0] * (1 + eta * Q4_NODES[:, 1]),
                            Q4_NODES[:, 1] * (1 + xi * Q4_NODES[:, 0])])


def q4_N(xi, eta):
    return 0.25 * (1 + xi * Q4_NODES[:, 0]) * (1 + eta * Q4_NODES[:, 1])


def q4_full(X, D, t):
    """Q4, 2x2 Gauss 완전적분 (C3D8 처럼 굽힘에서 전단잠김 발생)"""
    K = np.zeros((8, 8))
    for xi, eta in GAUSS_2x2:
        dN = q4_dN(xi, eta)
        J = dN @ X
        B = B_from_dNdx(np.linalg.solve(J, dN))
        K += B.T @ D @ B * np.linalg.det(J) * t
    return K, None


def q4_reduced(X, D, t, hg=0.0):
    """Q4R: 중심 1점 적분 (C3D8R 대응).
    hg > 0 이면 Flanagan-Belytschko 방식의 인공 hourglass 강성을 추가.
    extra 로 hourglass 강성 행렬을 돌려줌 (인공 에너지 ALLAE 계산용)."""
    dN = q4_dN(0.0, 0.0)
    J = dN @ X
    detJ = np.linalg.det(J)
    b = np.linalg.solve(J, dN)          # (2,4) 중심에서의 dN/dx
    B = B_from_dNdx(b)
    K = B.T @ D @ B * 4.0 * detJ * t    # 가중치 4 (=2x2 면적)
    Khg = np.zeros((8, 8))
    if hg > 0:
        h = np.array([1, -1, 1, -1], float)
        gam = h - (h @ X[:, 0]) * b[0] - (h @ X[:, 1]) * b[1]   # 선형장에 직교
        A = 4.0 * detJ
        scale = hg * D[0, 0] * t * A * np.sum(b * b)
        kg = scale * np.outer(gam, gam) / (gam @ gam)
        Khg[0::2, 0::2] = kg
        Khg[1::2, 1::2] = kg
    return K + Khg, Khg


def q6_incompatible(X, D, t):
    """QM6 (Wilson Q6 + Taylor 보정) : 내부 비적합 모드 2개를 정적축약.
    C3D8I 처럼 성근 메쉬로도 굽힘을 정확히 표현.
    extra 로 (Kaa, Kau) 를 돌려줌 -> 응력 복원용."""
    dN0 = q4_dN(0.0, 0.0)
    J0 = dN0 @ X
    detJ0 = np.linalg.det(J0)
    Kuu = np.zeros((8, 8)); Kua = np.zeros((8, 4)); Kaa = np.zeros((4, 4))
    for xi, eta in GAUSS_2x2:
        dN = q4_dN(xi, eta)
        J = dN @ X
        detJ = np.linalg.det(J)
        B = B_from_dNdx(np.linalg.solve(J, dN))
        dNa = np.array([[-2 * xi, 0.0], [0.0, -2 * eta]])        # d(1-xi^2), d(1-eta^2)
        Ba = B_from_dNdx(np.linalg.solve(J0, dNa) * detJ0 / detJ)  # Taylor 보정
        w = detJ * t
        Kuu += B.T @ D @ B * w
        Kua += B.T @ D @ Ba * w
        Kaa += Ba.T @ D @ Ba * w
    K = Kuu - Kua @ np.linalg.solve(Kaa, Kua.T)
    return K, (Kaa, Kua)


# ---------------------------------------------------------------- 삼각형
def t3(X, D, t):
    """CST: 요소 안에서 변형률 일정 (C3D4 대응)"""
    x, y = X[:, 0], X[:, 1]
    A2 = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
    b = np.array([y[1] - y[2], y[2] - y[0], y[0] - y[1]]) / A2
    c = np.array([x[2] - x[1], x[0] - x[2], x[1] - x[0]]) / A2
    B = B_from_dNdx(np.vstack([b, c]))
    return B.T @ D @ B * (A2 / 2) * t, None


TRI3_GAUSS = [((1/6, 1/6), 1/6), ((2/3, 1/6), 1/6), ((1/6, 2/3), 1/6)]


def t6_dN(r, s):
    """6절점 삼각형 (꼭짓점 0,1,2 / 변 중간 3:0-1, 4:1-2, 5:2-0) 의 d/d(r,s)"""
    L = 1 - r - s
    dNr = np.array([-(4 * L - 1), 4 * r - 1, 0, 4 * (L - r), 4 * s, -4 * s])
    dNs = np.array([-(4 * L - 1), 0, 4 * s - 1, -4 * r, 4 * r, 4 * (L - s)])
    return np.vstack([dNr, dNs])


def t6(X, D, t):
    """2차 삼각형: 변형률이 요소 안에서 선형 변화 (C3D10 대응)"""
    K = np.zeros((12, 12))
    for (r, s), w in TRI3_GAUSS:
        dN = t6_dN(r, s)
        J = dN @ X
        B = B_from_dNdx(np.linalg.solve(J, dN))
        K += B.T @ D @ B * np.linalg.det(J) * w * t
    return K, None


ELEMENTS = {
    "T3": dict(fn=t3, nen=3, order=1, label="T3  (~C3D4, linear tet)"),
    "T6": dict(fn=t6, nen=6, order=2, label="T6  (~C3D10, quadratic tet)"),
    "Q4": dict(fn=q4_full, nen=4, order=1, label="Q4  (~C3D8, full integ.)"),
    "Q4R": dict(fn=q4_reduced, nen=4, order=1, label="Q4R (~C3D8R, reduced)"),
    "Q6": dict(fn=q6_incompatible, nen=4, order=1, label="Q6  (~C3D8I, incompatible)"),
}


# ---------------------------------------------------------------- 메쉬
class Mesh:
    def __init__(self, nodes, elems, etype):
        self.nodes = np.asarray(nodes, float)
        self.elems = np.asarray(elems, int)
        self.etype = etype

    @property
    def ndof(self):
        return 2 * len(self.nodes)


def rect_mesh(L, H, nx, ny, etype, distort=None):
    """L x H 직사각형을 nx x ny 칸으로 나눈 구조격자.
    Q4/Q4R/Q6 : 사각형,  T3/T6 : 각 칸을 대각선으로 2개 삼각형.
    distort(x, y) -> (x', y') : 절점 위치를 일그러뜨리는 함수 (품질 실험용)"""
    order = ELEMENTS[etype]["order"]
    mx, my = nx * order, ny * order
    xs, ys = np.linspace(0, L, mx + 1), np.linspace(0, H, my + 1)
    XX, YY = np.meshgrid(xs, ys)               # (my+1, mx+1)
    nodes = np.column_stack([XX.ravel(), YY.ravel()])
    nid = lambda i, j: j * (mx + 1) + i
    elems = []
    for j in range(ny):
        for i in range(nx):
            a, b = i * order, j * order
            if etype in ("Q4", "Q4R", "Q6"):
                elems.append([nid(a, b), nid(a + 1, b), nid(a + 1, b + 1), nid(a, b + 1)])
            elif etype == "T3":
                elems.append([nid(a, b), nid(a + 1, b), nid(a + 1, b + 1)])
                elems.append([nid(a, b), nid(a + 1, b + 1), nid(a, b + 1)])
            elif etype == "T6":
                elems.append([nid(a, b), nid(a + 2, b), nid(a + 2, b + 2),
                              nid(a + 1, b), nid(a + 2, b + 1), nid(a + 1, b + 1)])
                elems.append([nid(a, b), nid(a + 2, b + 2), nid(a, b + 2),
                              nid(a + 1, b + 1), nid(a + 1, b + 2), nid(a, b + 1)])
    m = Mesh(nodes, elems, etype)
    if distort is not None:
        m.nodes = np.array([distort(x, y) for x, y in m.nodes])
        if order == 2:   # 변 중간 절점은 직선 변의 중점으로 다시 맞춤
            for e in m.elems:
                for mid, (p, q) in zip(e[3:], [(e[0], e[1]), (e[1], e[2]), (e[2], e[0])]):
                    m.nodes[mid] = 0.5 * (m.nodes[p] + m.nodes[q])
    return m


# ---------------------------------------------------------------- 조립/해석
def assemble(mesh, D, t=1.0, **kw):
    fn = ELEMENTS[mesh.etype]["fn"]
    rows, cols, vals, extras, Khg_list = [], [], [], [], []
    for e in mesh.elems:
        X = mesh.nodes[e]
        Ke, extra = fn(X, D, t, **kw) if kw else fn(X, D, t)
        dofs = np.ravel(np.column_stack([2 * e, 2 * e + 1]))
        rows.append(np.repeat(dofs, len(dofs)))
        cols.append(np.tile(dofs, len(dofs)))
        vals.append(Ke.ravel())
        extras.append(extra)
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(mesh.ndof, mesh.ndof))
    return K, extras


def solve(K, F, fixed_dofs):
    n = K.shape[0]
    fixed = np.zeros(n, bool); fixed[list(fixed_dofs)] = True
    free = ~fixed
    u = np.zeros(n)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), F[free])
    return u


def edge_load(mesh, node_ids_sorted, traction):
    """정렬된 경계 절점열에 균일 traction (tx, ty)를 일관하중으로 분배.
    1차: [1/2,1/2]*len,  2차: [1/6,2/3,1/6]*len"""
    F = np.zeros(mesh.ndof)
    order = ELEMENTS[mesh.etype]["order"]
    ids = list(node_ids_sorted)
    for k in range(0, len(ids) - 1, order):
        seg = ids[k:k + order + 1]
        length = np.linalg.norm(mesh.nodes[seg[-1]] - mesh.nodes[seg[0]])
        w = [0.5, 0.5] if order == 1 else [1 / 6, 2 / 3, 1 / 6]
        for n_, wi in zip(seg, w):
            F[2 * n_] += traction[0] * wi * length
            F[2 * n_ + 1] += traction[1] * wi * length
    return F


# ---------------------------------------------------------------- 응력 복원
def nodal_stress(mesh, u, D, extras):
    """요소별 응력을 절점으로 옮겨 평균 (Abaqus 의 averaged nodal stress 와 같은 개념).
    Q4/Q6 : 2x2 적분점 응력을 꼭짓점으로 외삽,  T3 : 상수,  T6 : 꼭짓점에서 직접 계산"""
    S = np.zeros((len(mesh.nodes), 3)); cnt = np.zeros(len(mesh.nodes))
    s3 = np.sqrt(3)
    for e, ex in zip(mesh.elems, extras):
        X = mesh.nodes[e]
        ue = np.ravel(np.column_stack([u[2 * e], u[2 * e + 1]]))
        if mesh.etype in ("Q4", "Q4R", "Q6"):
            if mesh.etype == "Q6":
                Kaa, Kua = ex
                alpha = -np.linalg.solve(Kaa, Kua.T @ ue)
                dN0 = q4_dN(0, 0); J0 = dN0 @ X; detJ0 = np.linalg.det(J0)
            gp_s = []
            for xi, eta in GAUSS_2x2:
                dN = q4_dN(xi, eta); J = dN @ X
                eps = B_from_dNdx(np.linalg.solve(J, dN)) @ ue
                if mesh.etype == "Q6":
                    dNa = np.array([[-2 * xi, 0.0], [0.0, -2 * eta]])
                    eps += B_from_dNdx(np.linalg.solve(J0, dNa) * detJ0 / np.linalg.det(J)) @ alpha
                gp_s.append(D @ eps)
            gp_s = np.array(gp_s)
            # 적분점(+-1/sqrt3) -> 꼭짓점(+-1) 외삽 : 꼭짓점을 자연좌표 sqrt3 배 위치로 보고 Q4 보간
            for a, (xi_n, eta_n) in enumerate(Q4_NODES):
                N = q4_N(xi_n * s3, eta_n * s3)
                S[e[a]] += N @ gp_s; cnt[e[a]] += 1
        elif mesh.etype == "T3":
            Ke_s = D @ B_from_dNdx(_t3_b(X)) @ ue
            for n_ in e:
                S[n_] += Ke_s; cnt[n_] += 1
        elif mesh.etype == "T6":
            for a, (r, s) in enumerate([(0, 0), (1, 0), (0, 1), (.5, 0), (.5, .5), (0, .5)]):
                dN = t6_dN(r, s); J = dN @ X
                S[e[a]] += D @ B_from_dNdx(np.linalg.solve(J, dN)) @ ue; cnt[e[a]] += 1
    return S / np.maximum(cnt, 1)[:, None]


def _t3_b(X):
    x, y = X[:, 0], X[:, 1]
    A2 = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
    return np.vstack([np.array([y[1] - y[2], y[2] - y[0], y[0] - y[1]]) / A2,
                      np.array([x[2] - x[1], x[0] - x[2], x[1] - x[0]]) / A2])


# ---------------------------------------------------------------- 메쉬 품질 (Mesh > Verify)
def quad_quality(X):
    """사각형 요소 1개의 품질 지표 : aspect ratio, 최소/최대 꼭짓점 각(deg)"""
    edges = [np.linalg.norm(X[(i + 1) % 4] - X[i]) for i in range(4)]
    ar = max(edges) / min(edges)
    angs = []
    for i in range(4):
        a, b = X[i - 1] - X[i], X[(i + 1) % 4] - X[i]
        angs.append(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    return ar, min(angs), max(angs)


def verify_quads(mesh, ar_max=10.0, ang_min=45.0, ang_max=135.0):
    """Abaqus Mesh > Verify 흉내 : 기준 위반 요소 수와 최악값"""
    q = np.array([quad_quality(mesh.nodes[e[:4]]) for e in mesh.elems])
    bad = (q[:, 0] > ar_max) | (q[:, 1] < ang_min) | (q[:, 2] > ang_max)
    return dict(n=len(q), n_bad=int(bad.sum()), worst_AR=q[:, 0].max(),
                min_angle=q[:, 1].min(), max_angle=q[:, 2].max(), bad_mask=bad)
