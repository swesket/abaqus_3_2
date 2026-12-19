# -*- coding: utf-8 -*-
"""
Abaqus/CAE 실습 스크립트 : 원공판 1/4 모델  Partition -> Structured Hex -> Verify
(Python 실습 4를 실제 Abaqus 3D 에서 그대로 해보기)

실행 (둘 중 하나)
  1) Abaqus/CAE  > File > Run Script... > 이 파일 선택
  2) 명령창 :  abaqus cae noGUI=hole_plate_partition.py

※ 이 스크립트는 Abaqus 가 없는 환경에서 작성되어 실행 검증을 하지 못했습니다.
   오류가 나면 메시지 창의 줄 번호를 보고 GUI 에서 같은 단계를 수동으로 해 보세요.
"""
from abaqus import *
from abaqusConstants import *
import mesh
import regionToolset

W, R, T = 10.0, 1.0, 1.0      # 판 1/4 크기, 구멍 반지름, 두께
SEED = 0.5                    # Seed > Part : 전체 요소 크기
N_RAD, BIAS = 16, 8.0         # 반경방향 엣지 seed 개수, bias ratio
DO_PARTITION = True           # False 로 두고 색을 먼저 확인해 보기 (노랑=Sweep)
RUN_JOB = False               # True 면 해석까지 실행

# ------------------------------------------------------------------ Part
m = mdb.Model(name='HolePlate')
s = m.ConstrainedSketch(name='profile', sheetSize=50.0)
s.Line(point1=(R, 0.0), point2=(W, 0.0))
s.Line(point1=(W, 0.0), point2=(W, W))
s.Line(point1=(W, W), point2=(0.0, W))
s.Line(point1=(0.0, W), point2=(0.0, R))
s.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, R), point2=(R, 0.0), direction=CLOCKWISE)
p = m.Part(name='Plate', dimensionality=THREE_D, type=DEFORMABLE_BODY)
p.BaseSolidExtrude(sketch=s, depth=T)

# ------------------------------------------------------------------ Partition (Cell : Define cutting plane > 3 Points)
c45 = R * 0.7071067811865476
if DO_PARTITION:
    d1 = p.DatumPointByCoordinate(coords=(c45, c45, 0.0))
    d2 = p.DatumPointByCoordinate(coords=(W, W, 0.0))
    d3 = p.DatumPointByCoordinate(coords=(W, W, T))
    p.PartitionCellByPlaneThreePoints(cells=p.cells, point1=p.datums[d1.id],
                                      point2=p.datums[d2.id], point3=p.datums[d3.id])

# ------------------------------------------------------------------ Seed
p.seedPart(size=SEED, deviationFactor=0.1, minSizeFactor=0.1)
# 반경방향 엣지(아래변, 왼변, 대각선)에 bias : 구멍 쪽을 조밀하게
radial_pts = [((0.5 * (R + W), 0.0, z),) for z in (0.0, T)] + \
             [((0.0, 0.5 * (R + W), z),) for z in (0.0, T)]
if DO_PARTITION:
    mid = 0.5 * (c45 + W)
    radial_pts += [((mid, mid, z),) for z in (0.0, T)]
radial = p.edges.findAt(*radial_pts)
# 엣지 방향에 따라 조밀한 쪽이 반대로 나올 수 있음 -> 화면 확인 후 end1Edges <-> end2Edges 교체
p.seedEdgeByBias(biasMethod=SINGLE, end1Edges=radial, ratio=BIAS, number=N_RAD,
                 constraint=FINER)

# ------------------------------------------------------------------ Mesh controls / element type
if DO_PARTITION:
    p.setMeshControls(regions=p.cells, elemShape=HEX, technique=STRUCTURED)
else:
    p.setMeshControls(regions=p.cells, elemShape=HEX, technique=SWEEP)
p.setElementType(regions=(p.cells,), elemTypes=(
    mesh.ElemType(elemCode=C3D8I, elemLibrary=STANDARD),
    mesh.ElemType(elemCode=C3D6, elemLibrary=STANDARD),
    mesh.ElemType(elemCode=C3D10, elemLibrary=STANDARD)))
p.generateMesh()
print('nodes = %d, elements = %d' % (len(p.nodes), len(p.elements)))

# ------------------------------------------------------------------ Verify
chk = p.verifyMeshQuality(criterion=ANALYSIS_CHECKS)
print('Analysis checks : errors = %d, warnings = %d'
      % (len(chk['failedElements']), len(chk['warningElements'])))
ar = p.verifyMeshQuality(criterion=ASPECT_RATIO, threshold=10.0)
print('Aspect ratio > 10 : %d elements' % len(ar['failedElements']))

# ------------------------------------------------------------------ Material / BC / Load / Job
m.Material(name='Steel').Elastic(table=((200000.0, 0.3),))
m.HomogeneousSolidSection(name='Sec', material='Steel', thickness=None)
p.SectionAssignment(region=regionToolset.Region(cells=p.cells), sectionName='Sec')

a = m.rootAssembly
a.DatumCsysByDefault(CARTESIAN)
inst = a.Instance(name='Plate-1', part=p, dependent=ON)
m.StaticStep(name='Load', previous='Initial')

e = 1e-6
fx0 = inst.faces.getByBoundingBox(xMin=-e, xMax=e, yMin=-e, yMax=W + e, zMin=-e, zMax=T + e)
fy0 = inst.faces.getByBoundingBox(xMin=-e, xMax=W + e, yMin=-e, yMax=e, zMin=-e, zMax=T + e)
fz0 = inst.faces.getByBoundingBox(xMin=-e, xMax=W + e, yMin=-e, yMax=W + e, zMin=-e, zMax=e)
fxW = inst.faces.getByBoundingBox(xMin=W - e, xMax=W + e, yMin=-e, yMax=W + e, zMin=-e, zMax=T + e)
m.XsymmBC(name='SymX', createStepName='Initial', region=a.Set(faces=fx0, name='X0'))
m.YsymmBC(name='SymY', createStepName='Initial', region=a.Set(faces=fy0, name='Y0'))
m.ZsymmBC(name='SymZ', createStepName='Initial', region=a.Set(faces=fz0, name='Z0'))
m.Pressure(name='Tension', createStepName='Load',
           region=a.Surface(side1Faces=fxW, name='Right'), magnitude=-1.0)   # 음압 = 인장 1 MPa

job = mdb.Job(name='HolePlate', model='HolePlate')
if RUN_JOB:
    job.submit(consistencyChecking=OFF)
    job.waitForCompletion()
    print('Done. Visualization 에서 S11 최대값 (구멍 위 (0,R)) 확인 -> Kt ~ 3.1 기대')
else:
    job.writeInput(consistencyChecking=OFF)
    print('HolePlate.inp 작성 완료 (RUN_JOB=True 로 바꾸면 해석 실행)')
