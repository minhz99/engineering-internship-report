# -*- coding: utf-8 -*-
"""Tính toán hệ thống tách chất lỏng từ khí nhiệt phân, 300 kg sinh khối/ngày đêm.

Chạy:  pip install -r requirements.txt ; python tinh_toan.py
Kết quả ghi vào ../So_lieu_tinh_toan.tex (macro LaTeX) và ../Du_lieu/*.dat (số liệu đồ thị).
Mọi con số tính toán trong báo cáo lấy từ tệp này; đổi đầu vào ở mục 1 rồi biên dịch lại.
"""
import math, os
import numpy as np
from scipy.optimize import brentq
from thermo import Chemical

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..')
os.makedirs(os.path.join(OUT, 'Du_lieu'), exist_ok=True)
R, P0 = 8.314462, 101325.0
K0 = 273.15
M = {}                                   # tên macro -> chuỗi


def vn(x, n=1):
    """Định dạng số kiểu Việt Nam cho LaTeX."""
    s = f'{x:,.{n}f}'
    return s.replace(',', '§').replace('.', '{,}').replace('§', '.')


def put(name, x, n=1):
    assert name.isalpha() and name not in M, name
    M[name] = x if isinstance(x, str) else vn(x, n)


# ===================== 1. ĐẦU VÀO =====================
CS = 300.0                 # kg/ngày đêm, sinh khối cấp vào (nguyên trạng)
AM = 0.10                  # độ ẩm sinh khối sau sấy
AM_VN = 0.07               # độ ẩm viên nén mùn cưa thông (Yang 2014)
TRO = .032 / (1 - AM_VN)   # tro, cơ sở khô (Yang 2014)
UC, UH, UO = [v / (1 - AM_VN - .032) for v in (.475, .053, .364)]   # cơ sở khô không tro (Yang 2014)
N2 = 0.30                  # kg/h, khí N2 thổi chèn
T_VAO, T_1, T_2 = 450.0, 120.0, 40.0  # độC: vào bộ ngưng 1, ra bộ 1, ra bộ 2
T_DAU = 95.0               # độC, dầu tải nhiệt trung bình
TW1, TW2 = 32.0, 37.0      # độC, nước làm mát vào/ra
H_NUOC = 3.39e6 - 2.12e3 * 50          # J/kg, nước lỏng 20 độC -> hơi 450 độC (3,39 MJ/kg ở 500 độC, Fonseca & Funke)
RF_HAC, RF_N = 2.0e-3, 0.35e-3        # m2K/W, bám bẩn phía hơi / phía nước

m_bm = CS / 24
m_kho = m_bm * (1 - AM)

# Hiệu suất: viên nén mùn cưa thông, lò vít tải 6 kg/h, 450 độC (Yang 2014), chuẩn hóa về 100%
y_than, y_long, y_khi = 28.5, 54.3, 17.7
s_y = y_than + y_long + y_khi
y_than, y_long, y_khi = [100 * v / s_y for v in (y_than, y_long, y_khi)]
y_huuco, y_nuoc_pha = .341 * y_long, .659 * y_long      # pha hữu cơ, pha nước
w_OP = .154                                             # nước trong pha hữu cơ (đo)
# than, dầu, khí (Yang 2014): C, H, O tính theo phần khối lượng
THAN_CH = {'C': .7560, 'H': .0338, 'O': .1020, 'tro': .106, 'HHV': 30.1}
OIL_CH = {'C': .5569, 'H': .0793, 'O': .3602}
KHI = ['carbon dioxide', 'carbon monoxide', 'methane', 'hydrogen']
xk = np.array([50.27, 34.70, 7.24, 2.24]); xk /= xk.sum()       # bỏ N2 thổi chèn
_MK = np.array([44.010, 28.010, 16.043, 2.016])
_wC = 12.011 * (xk * [1, 1, 1, 0]).sum() / (xk * _MK).sum()
# pha nước không được phân tích: cacbon lấy theo hiệu, chất khô của pha nước chứa 50% C (dải đo 49,6-52,2%, Wijst 2021)
C_KHO_PN = .50
C_pn = 47.5 - y_than * THAN_CH['C'] - y_huuco * OIL_CH['C'] - y_khi * _wC
hc_pn = C_pn / C_KHO_PN
w_AP = 1 - hc_pn / y_nuoc_pha
nuoc_tong = w_AP * y_nuoc_pha + w_OP * y_huuco
Y_than = y_than / 100 / (1 - AM_VN)
Y_khi = y_khi / 100 / (1 - AM_VN)
Y_npu = (nuoc_tong / 100 - AM_VN) / (1 - AM_VN)
Y_hc = 1 - Y_than - Y_khi - Y_npu
KB = {'A': (Y_than, Y_khi, Y_npu, Y_hc)}

m_than, m_khi, m_npu, m_hc = [m_kho * v for v in KB['A']]
m_am = m_bm * AM
m_nuoc = m_am + m_npu
m_long = m_nuoc + m_hc

# Hỗn hợp đại diện cho phần hữu cơ (khối lượng) 
HC = [('acetic acid', .20), ('hydroxyacetone', .18), ('methanol', .05), ('furfural', .04), ('phenol', .04),
      ('m-cresol', .04), ('guaiacol', .08), ('levoglucosan', .17), ('oligome', .20)]
M_OLI, HV_OLI = 400.0, 500e3           # g/mol; J/kg

ten = [k for k in KHI] + ['nitrogen', 'water'] + [k for k, _ in HC]
nK = len(KHI) + 1                      # số cấu tử không ngưng
ch = {k: Chemical(k) for k in ten if k != 'oligome'}
MW = np.array([M_OLI if k == 'oligome' else ch[k].MW for k in ten]) / 1000
MWk = (xk * MW[:len(KHI)]).sum()


def dong(mk, mw, mhc, mn2=N2):
    n = np.zeros(len(ten))
    n[:len(KHI)] = mk / MWk * xk
    n[len(KHI)] = mn2 / .028014
    n[len(KHI) + 1] = mw / MW[len(KHI) + 1]
    for i, (k, w) in enumerate(HC):
        n[len(KHI) + 2 + i] = mhc * w / MW[len(KHI) + 2 + i]
    return n                            # mol/h (kg / (kg/mol))


_ps, _hv, _cpg = {}, {}, {}


def psat(k, T):
    if k == 'oligome':
        return 0.0
    return _ps.setdefault((k, round(T, 3)), ch[k].VaporPressure(T))


def hvap(k, T):                          # J/mol
    if k == 'oligome':
        return HV_OLI * M_OLI / 1000
    return _hv.setdefault((k, round(T, 3)), ch[k].EnthalpyVaporization(min(T, 0.97 * ch[k].Tc)) or 0.0)


def cpg(k, T):
    if k == 'oligome':
        return 1.8 * M_OLI
    return _cpg.setdefault((k, round(T, 3)), ch[k].HeatCapacityGas(T))


CPL = np.array([0] * nK + [4.19e3 * .018015] + [2.2e3 * m for m in MW[nK + 1:]])  # J/molK


def flash(F, T):
    """Cân bằng lỏng-hơi, định luật Raoult; trả về (hơi, lỏng) mol/h."""
    K = np.array([1e12] * nK + [(psat(k, T) / P0 if F[nK + i] > 0 else 1.0) for i, k in enumerate(ten[nK:])])
    z = F / F.sum()
    g = lambda v: (z * (K - 1) / (1 + v * (K - 1))).sum()
    if K[-1] > 0 and g(1.0) >= 0:
        return F.copy(), 0 * F
    if g(1 - 1e-9) >= 0:
        return F.copy(), 0 * F
    v = brentq(g, z[:nK].sum() * .5, 1 - 1e-9, xtol=1e-14)
    L = z / (1 + v * (K - 1)) * (1 - v) * F.sum()
    L[:nK] = 0
    L[K == 0] = F[K == 0]
    return F - L, L


def H_dong(V, L, T):
    """Entanpi (J/h), mốc: khí lý tưởng 25 độC; tích phân cp bằng hình thang."""
    Ts = np.linspace(298.15, T, 9) if T > 298.16 else np.array([298.15, T])
    h = 0
    for i, k in enumerate(ten):
        if V[i] + L[i] == 0:
            continue
        s = np.trapezoid([cpg(k, t) for t in Ts], Ts)
        h += V[i] * s
        if L[i] > 0:
            h += L[i] * (s - hvap(k, T))
    return h


def kg(n, a=0, b=None):
    return float((n * MW)[a:b].sum())


F0 = dong(m_khi, m_nuoc, m_hc)
iW = nK
# ----- kiểm tra cacbon -----
C_sk = m_kho * (1 - TRO) * UC
nC = np.array([1, 1, 1, 0])
C_khi = float((m_khi / MWk * xk * nC).sum() * .012011)
TRO_THAN = THAN_CH['tro']
w_Cthan = THAN_CH['C']
C_than = m_than * w_Cthan
# cacbon và nhiệt trị thấp (MJ/kg) của cấu tử hữu cơ: C, H, O từ công thức phân tử; oligome lấy C65 H6 O29 (% khối lượng)
_ct = {'acetic acid': (2, 4, 2, 13.1), 'hydroxyacetone': (3, 6, 2, None), 'methanol': (1, 4, 1, 19.9), 'furfural': (5, 4, 2, 23.4), 'phenol': (6, 6, 1, 31.0),
       'm-cresol': (7, 8, 1, 32.6), 'guaiacol': (7, 8, 2, None), 'levoglucosan': (6, 10, 5, None)}
LHV_CT, C_CT = {}, {}
for k_, (c_, h_, o_, q_) in _ct.items():
    mm = 12.011 * c_ + 1.008 * h_ + 15.999 * o_
    c, h, o = 1201.1 * c_ / mm, 100.8 * h_ / mm, 1599.9 * o_ / mm
    C_CT[k_] = c / 100
    LHV_CT[k_] = q_ if q_ else .3491 * c + 1.1783 * h - .1034 * o - 2.442 * 9 * h / 100   # Channiwala - Parikh
C_CT['oligome'] = .65
LHV_CT['oligome'] = .3491 * 65 + 1.1783 * 6 - .1034 * 29 - 2.442 * 9 * 6 / 100
C_hc = m_hc * sum(w * C_CT[k_] for k_, w in HC)
put('Cong', C_than + C_khi + C_hc, 2); put('Ckhep', 100 * (C_than + C_khi + C_hc) / C_sk, 0); put('Cvao', 100 * sum(w * C_CT[k_] for k_, w in HC), 0)
put('Cthieu', 100 - 100 * (C_than + C_khi + C_hc) / C_sk, 0); put('wCthan', 100 * w_Cthan); put('Csk', C_sk, 2); put('Ckhi', C_khi, 2); put('Cthan', C_than, 2); put('Chc', C_hc, 2)

# ===================== 2. NGƯNG TỤ PHÂN ĐOẠN =====================
V1, L1 = flash(F0, T_1 + K0)
V2, L2 = flash(V1, T_2 + K0)
nuoc_oligo = F0[-1]
H0 = H_dong(F0, 0 * F0, T_VAO + K0)
# nhiệt độ vào phải cao hơn điểm sương
H1 = H_dong(V1, L1, T_1 + K0)
H1v = H_dong(V1, 0 * V1, T_1 + K0)
H2 = H_dong(V2, L2, T_2 + K0)
Q1, Q2 = (H0 - H1) / 3600, (H1v - H2) / 3600
Q1h = (H0 - H_dong(F0, 0 * F0, T_1 + K0)) / 3600
Q2h = (H1v - H_dong(V1, 0 * V1, T_2 + K0)) / 3600


def suong(F, bo_oligo=True):
    G = F.copy()
    if bo_oligo:
        G[-1] = 0
    z = G / G.sum()
    fn = lambda T: sum(z[i] * P0 / max(psat(ten[i], T), 1e-30) for i in range(nK, len(ten)) if z[i] > 0) - 1
    return brentq(fn, 280, 640) - K0


F_nh = F0.copy(); F_nh[-2:] = 0
Td_hc, Td_nhe = suong(F0), suong(F_nh)
yW1 = V1[iW] / V1.sum()
Td_nuoc = brentq(lambda T: psat('water', T) - yW1 * P0, 280, 400) - K0

# đường cong ngưng tụ
with open(os.path.join(OUT, 'Du_lieu', 'duong_ngung.dat'), 'w') as fo:
    fo.write('T tong nuoc huuco nuocphantram\n')
    for T in range(200, 28, -4):
        V, L = flash(F0, T + K0)
        lw = L[iW] * MW[iW]; lh = kg(L) - lw
        fo.write(f'{T} {kg(L):.4f} {lw:.4f} {lh:.4f} {100*lw/max(kg(L),1e-9):.2f}\n')
with open(os.path.join(OUT, 'Du_lieu', 'nhiet_do_cap1.dat'), 'w') as fo:
    fo.write('T L1 nuocL1 nuocL2 axitL1\n')
    for T in range(70, 171, 5):
        V, L = flash(F0, T + K0); _, Lb = flash(V, T_2 + K0)
        ia = ten.index('acetic acid')
        fo.write(f'{T} {kg(L):.3f} {100*L[iW]*MW[iW]/kg(L):.2f} {100*Lb[iW]*MW[iW]/kg(Lb):.2f} {100*L[ia]*MW[ia]/kg(L):.2f}\n')

# ===================== 3. TÍNH CHẤT KHÍ =====================
rho = lambda V, T: P0 * kg(V) / V.sum() / (R * T)
Vdot = lambda V, T: V.sum() * R * T / P0 / 3600          # m3/s


def mu(T): return 1.76e-5 * (T / 298.15) ** .72 * .82    # Pa.s, hỗn hợp CO2/CO/hơi nước (xấp xỉ)
def lam(T): return 0.0215 * (T / 298.15) ** .95          # W/mK (xấp xỉ)
def cp_khoi(V, T): return sum(V[i] * cpg(ten[i], T) for i in range(len(ten))) / kg(V)


def h_khi(V, T, di, L, n):
    G = kg(V) / 3600 / (n * math.pi * di ** 2 / 4)
    Re = G * di / mu(T); Pr = cp_khoi(V, T) * mu(T) / lam(T)
    Gz = Re * Pr * di / L
    Nu = 3.66 + .0668 * Gz / (1 + .04 * Gz ** (2 / 3))    # Hausen, chảy tầng
    if Re > 2300:
        Nu = max(Nu, .023 * Re ** .8 * Pr ** .33)
    return Nu * lam(T) / di, Re


def ngung(F, Ta, Tb, T_mat, h_mat, rf_mat, di, do, L, n, h_mang, N=60, kt=16.0):
    """Tích phân diện tích theo Silver/Bell-Ghaly; T_mat(q) là nhiệt độ môi chất theo phần nhiệt đã trao."""
    Ts = np.linspace(Ta, Tb, N + 1) + K0
    st = [(F.copy(), 0 * F)] + [flash(F, T) for T in Ts[1:]]   # vào: toàn bộ ở thể hơi
    H = np.array([H_dong(V, Lq, T) for (V, Lq), T in zip(st, Ts)])
    q = (H[0] - H) / 3600
    A, Qs, UA, tw = 0., 0., 0., []
    for i in range(N):
        T = (Ts[i] + Ts[i + 1]) / 2; V = (st[i][0] + st[i + 1][0]) / 2
        dq = q[i + 1] - q[i]
        dqs = kg(V) / 3600 * cp_khoi(V, T) * (Ts[i] - Ts[i + 1])
        hg, Re = h_khi(V, T, di, L, n)
        Z = min(1., dqs / dq)
        r_g = Z / hg + 1 / h_mang + RF_HAC
        r_t = (do * math.log(do / di) / (2 * kt)) * di / do + (rf_mat + 1 / h_mat) * di / do
        U = 1 / (r_g + r_t)
        Tm = T_mat((q[i] + q[i + 1]) / 2 / q[-1]) + K0
        dT = T - Tm
        dA = dq / (U * dT); A += dA; UA += U * dA
        tw.append((T - K0, Tm + (T - Tm) * U * r_t - K0, U, A, Tm - K0, Z))
    return A, q[-1], UA / A, tw


# --- Bộ ngưng cấp 1: ống DN32, 38x2, inox 316L ---
di1, do1, n1, Lg1 = .034, .038, 19, 1.5
def kern(m, Ds, B, Pt, do, mu_, k_, cp_):
    """Hệ số tỏa nhiệt phía vỏ theo Kern; ống xếp tam giác đều."""
    De = 3.464 * Pt ** 2 / (math.pi * do) - do
    G_ = m / (Ds * B * (Pt - do) / Pt)
    Re_ = G_ * De / mu_
    return .36 * Re_ ** .55 * (cp_ * mu_ / k_) ** (1 / 3) * k_ / De, Re_


m_dau = Q1 / (2100 * 5)                 # kg/s dầu tải nhiệt, dT = 5 K
h_dau, Re_dau = kern(m_dau, .265, .15, .048, do1, 4.2e-3, .13, 2100.)
A1, q1, U1, tr1 = ngung(F0, T_VAO, T_1, lambda s: T_DAU + 2.5 - 5 * s, h_dau, .18e-3, di1, do1, Lg1, n1, 300.)
A1c = n1 * math.pi * di1 * Lg1
# --- Bộ ngưng cấp 2: ống 25x2 (DN20), hơi đi trong ống ---
di2, do2, n2, Lg2 = .021, .025, 19, 1.2
Ds2 = .1683 - 2 * .0034
mw = Q2 / (4.18 * (TW2 - TW1)) / 1000                    # kg/s
h_nuoc, Re_nuoc = kern(mw, Ds2, .06, .032, do2, 7.5e-4, .62, 4180.)
A2, q2, U2, tr2 = ngung(V1, T_1, T_2, lambda s: TW2 - (TW2 - TW1) * s, h_nuoc, RF_N, di2, do2, Lg2, n2, 1500.)
A2c = n2 * math.pi * di2 * Lg2
for nm, tr in (('cap1', tr1), ('cap2', tr2)):
    with open(os.path.join(OUT, 'Du_lieu', f'{nm}.dat'), 'w') as fo:
        fo.write('T Tw U A Tm Z\n'); [fo.write(' '.join(f'{v:.4f}' for v in r) + '\n') for r in tr]


def ra_nhiet(F, Ta, A_co, Tmin, fT, h_m, rf, di, do, L, n, hm):
    """Nhiệt độ ra khi diện tích đã cố định."""
    g = lambda Tb: ngung(F, Ta, Tb, fT, h_m, rf, di, do, L, n, hm, N=30)[0] - A_co
    if g(Tmin) < 0:                       # dư diện tích: ra tới sát nhiệt độ môi chất
        return Tmin
    return brentq(g, Tmin, Ta - 5, xtol=.05)


# ===================== 4. XYCLON =====================
Vc = Vdot(F0, T_VAO + K0)
rhoc, muc = rho(F0, T_VAO + K0), mu(T_VAO + K0)
D_xy = .065                              # Stairmand hiệu suất cao: a=0,5D; b=0,2D; De=0,5D
axy, bxy = .5 * D_xy, .2 * D_xy
v_xy = Vc / (axy * bxy)
d50 = math.sqrt(9 * muc * bxy / (2 * math.pi * 6 * v_xy * (1200 - rhoc)))
dp_xy = 6.4 * rhoc * v_xy ** 2 / 2
with open(os.path.join(OUT, 'Du_lieu', 'xyclon.dat'), 'w') as fo:
    fo.write('d eta\n')
    for d in np.linspace(.2, 15, 60):
        fo.write(f'{d:.3f} {100/(1+(d50*1e6/d)**2):.2f}\n')

# ===================== 5. ESP =====================
V_esp = Vdot(V1, T_1 + K0)
b_esp, a_day, L_esp, w_esp = .052, .0005, 1.0, .05
A_esp = 2 * math.pi * b_esp * L_esp
eta_esp = 1 - math.exp(-w_esp * A_esp / V_esp)
eta_esp2 = 1 - math.exp(-.02 * A_esp / V_esp)
v_esp = V_esp / (math.pi * b_esp ** 2)
dl = 293.15 / (T_1 + K0)
E_c = 3.126e6 * .82 * dl * (1 + .0301 / math.sqrt(dl * a_day))
V_c = a_day * E_c * math.log(b_esp / a_day)

# ===================== 6. BÌNH TÁCH GIỌT, BÍT THỦY LỰC, QUẠT =====================
V_ko = Vdot(V2, T_2 + K0); rhoG = rho(V2, T_2 + K0)
v_ko = .0535 * math.sqrt((1000 - rhoG) / rhoG)
D_ko_min = math.sqrt(4 * V_ko / math.pi / v_ko)
D_ko = .20
v_kot = 4 * V_ko / math.pi / D_ko ** 2
# trở lực (Pa)
di50 = .0545
v50n, v50l = Vc / (math.pi * di50 ** 2 / 4), V_ko / (math.pi * di50 ** 2 / 4)


def dp_ong(V, T, di, L, n, xi=2.5):
    v = Vdot(V, T) / (n * math.pi * di ** 2 / 4); Re = rho(V, T) * v * di / mu(T)
    fr = 64 / Re if Re < 2300 else .3164 / Re ** .25
    return (fr * L / di + xi) * rho(V, T) * v ** 2 / 2, v, Re


dp1, v1, Re1 = dp_ong(F0, 560., di1, Lg1, n1)
dp2, v2, Re2 = dp_ong(V1, 345., di2, Lg2, n2)
dpo, _, _ = dp_ong(F0, T_VAO + K0, di50, 8, 1, 8)
dp_ko, dp_bit, dp_dot, dp_ESP = 30., 500., 1000., 20.
dp_sach = dp_xy + dp1 + dp2 + dpo + dp_ko + dp_bit + dp_dot + dp_ESP
dp_quat = 2 * (dp_xy + dp1 + dp2 + dpo + dp_ko + dp_ESP) + dp_bit + dp_dot
P_quat = 1.5 * V_ko * dp_quat / .30

# ===================== 7. CÁCH NHIỆT ỐNG NÓNG =====================
def ton_nhiet(do, day, L, Tk, k=.065, ho=10., Ta=30.):
    r1, r2 = do / 2, do / 2 + day
    return (Tk - Ta) / (math.log(r2 / r1) / (2 * math.pi * k * L) + 1 / (ho * 2 * math.pi * r2 * L)), r2


L_nong = 3.0
q_ong, r2 = ton_nhiet(.0603, .08, L_nong, T_VAO)
C_kh = kg(F0) / 3600 * cp_khoi(F0, 730.)
dT_ong = (T_VAO - 30) * (1 - math.exp(-q_ong / (T_VAO - 30) / C_kh))
T_vo = 30 + q_ong / (10 * 2 * math.pi * r2 * L_nong)

# ===================== 8. BỒN CHỨA, NƯỚC, NĂNG LƯỢNG =====================
m1, m2 = kg(L1), kg(L2)
ngay = 7
V_dn = m1 * 24 * ngay / 1200 / .8
V_pn = m2 * 24 * ngay / 1030 / .8
LHV = {'carbon monoxide': 282.98, 'methane': 802.3, 'ethylene': 1323.1, 'ethane': 1428.6, 'propane': 2043.1,
       'hydrogen': 241.8}               # kJ/mol
q_k = sum(xk[i] * LHV.get(k, 0) for i, k in enumerate(KHI))   # kJ/mol
LHV_kg = q_k / MWk / 1000; LHV_m3 = q_k / (R * 298.15 / P0) / 1000
P_khi = m_khi / MWk * q_k / 3600         # kW
Qnp1, Qnp2 = 1.1 * m_kho / 3.6, 1.6 * m_kho / 3.6
Qam = m_am * H_NUOC / 3.6e6
# LFL khí khô (không N2), Le Chatelier
LFL = {'carbon monoxide': 12.5, 'methane': 5.0, 'ethylene': 2.7, 'ethane': 3.0, 'propane': 2.1, 'hydrogen': 4.0}
xc = {k: xk[i] for i, k in enumerate(KHI) if k in LFL}
lfl = sum(xc.values()) / sum(v / LFL[k] for k, v in xc.items()) / sum(xc.values())

# ===================== 9. CƠ KHÍ =====================
Pd, S316, E_h = .30, 115.0, .7            # MPa (áp suất phía vỏ), ứng suất cho phép (chọn, thận trọng), hệ số mối hàn
s1 = Pd * 273 / (2 * S316 * E_h - Pd)
Ds1 = .273 - .008
tw_max = max(r[1] for r in tr1)
T_ong = np.mean([r[1] for r in tr1])
gian = (16.5e-6 * (T_ong - 20) - 12e-6 * (T_DAU - 20)) * Lg1 * 1000        # ống 316L, vỏ thép cacbon; lắp ở 20 độC
F_vo, F_ong = math.pi * .269 * .004, n1 * math.pi * (do1 - .002) * .002
s_nhiet = 195e3 * gian / (Lg1 * 1000) * F_vo / (F_vo + F_ong)              # MPa, nén dọc trục trong ống
rs = 7950.
kl = lambda do, t, L: math.pi * (do - t) * t * L * rs
kl1 = n1 * kl(do1, .002, Lg1) + kl(.273, .004, Lg1 + .5) + 2 * math.pi / 4 * .34 ** 2 * .012 * rs + 2 * math.pi / 4 * .34 ** 2 * .012 * rs + 8
kl2 = n2 * kl(do2, .002, Lg2) + kl(.1683, .0034, Lg2 + .5) + 4 * math.pi / 4 * .24 ** 2 * .012 * rs + 6
klx = 6.; klesp = kl(.108, .002, 1.4) + kl(.159, .003, 1.1) + 10
klko = kl(.2, .003, .7) + 5
tamV = lambda V, t: 1.15 * 5.54 * V ** (2 / 3) * t * rs    # bồn trụ đứng H = D

# ===================== 10. KỊCH BẢN =====================
def phuong_an(mk, mw_, mhc, tai=1.0, A1c=A1c, A2c=A2c, T_DAU=T_DAU):
    F = dong(mk * tai, mw_ * tai, mhc * tai)
    try:
        t1 = ra_nhiet(F, T_VAO, A1c, T_DAU - 2.0, lambda s: T_DAU + 2.5 - 5 * s, h_dau, .18e-3, di1, do1, Lg1, n1, 300.)
    except ValueError:
        t1 = float('nan')
    V, L = flash(F, t1 + K0)
    t2 = ra_nhiet(V, t1, A2c, TW1 + .3, lambda s: TW2 - (TW2 - TW1) * s, h_nuoc, RF_N, di2, do2, Lg2, n2, 1500.)
    Vb, Lb = flash(V, t2 + K0)
    return t1, t2, kg(L), kg(Lb), kg(F, nK), 100 * L[iW] * MW[iW] / kg(L)


KBS = {
    'A': (m_khi, m_nuoc, m_hc),
    'B': (.20 * m_kho, m_am + .5 * .40 * m_kho, .5 * .40 * m_kho),
    'C': (.396 * m_bm, m_am + .10 * m_bm, (.299 - .10 - AM) * m_bm),
}
# D: gỗ bulô, tầng cố định, nội suy 500 độC giữa 400 và 550 độC, ẩm 6,6% (van der Wijst 2021)
lerp = lambda a, b: a + (500 - 400) / 150 * (b - a)
W_D = .066
yD = np.array([lerp(28, 23), lerp(44, 44), lerp(13, 12), lerp(14, 21)]); yD /= yD.sum()     # than, pha nước, pha hữu cơ, khí
w_APD = lerp(46.5, 57.1) / 100
nuoc_D = yD[1] * w_APD + yD[2] * .12
YD = {'than': yD[0] / (1 - W_D), 'khi': yD[3] / (1 - W_D), 'npu': (nuoc_D - W_D) / (1 - W_D)}
YD['hc'] = 1 - sum(YD.values())
KBS['D'] = (YD['khi'] * m_kho, m_am + YD['npu'] * m_kho, YD['hc'] * m_kho)
# E: trấu, nhiệt phân trung gian 450 độC (Abu Bakar & Titiloye 2013): than, lỏng, khí; nước trong chất lỏng; ẩm nguyên liệu
W_E, w_LE = .0843, .526
yE = np.array([41.92, 39.61, 18.47]) / 100
YE = {'than': yE[0] / (1 - W_E), 'khi': yE[2] / (1 - W_E), 'npu': (yE[1] * w_LE - W_E) / (1 - W_E)}
YE['hc'] = 1 - sum(YE.values())
KBS['E'] = (YE['khi'] * m_kho, m_am + YE['npu'] * m_kho, YE['hc'] * m_kho)
xkE = np.array([75.40, 9.14, 2.06, 0.]); xkE /= xkE.sum()
MWkE = (xkE * MW[:len(KHI)]).sum()
rows = []
for k in 'ABCDE':
    goc_khi = xk, MWk
    if k == 'E':
        xk, MWk = xkE, MWkE
    r = phuong_an(*KBS[k]); rows.append((k, 100, *r))
    if k == 'E':
        _V1 = flash(dong(*KBS['E']), r[0] + K0)[0]
        V2E = flash(_V1, r[1] + K0)[0]                     # khí tới buồng đốt khi chạy trấu
    xk, MWk = goc_khi
for t in (.5, .75, 1.25):
    rows.append(('A', 100 * t, *phuong_an(*KBS['A'], tai=t)))
for r in rows:
    k = {'A': 'KA', 'B': 'KB', 'C': 'KC', 'D': 'KD', 'E': 'KE'}[r[0]] + {100: 'x', 50: 'nam', 75: 'bay', 125: 'muoi'}[int(r[1])]
    put(k + 'Tmot', r[2], 0); put(k + 'Thai', '$<$33' if r[3] < TW1 + .5 else vn(r[3], 0)); put(k + 'wmot', r[7], 1); put(k + 'mmot', r[4], 2); put(k + 'mhai', r[5], 2)
    put(k + 'vao', r[6], 2); put(k + 'eta', 100 * (r[4] + r[5]) / r[6], 1)
put('VdnA', rows[0][4] * 24 * ngay / 1200 / .8 * 1000, 0)
put('VdnD', rows[3][4] * 24 * ngay / 1200 / .8 * 1000, 0)
assert rows[3][0] == 'D' and rows[3][4] * 24 * ngay / 1200 / .8 < .5      # bồn T-101 500 L đủ cho trường hợp D
# nâng nhiệt độ dầu để giữ khí ra E-101 ở 115 độC khi tải thấp
for t, nm in ((.5, 'nam'), (.75, 'bay')):
    Td = brentq(lambda x: phuong_an(*KBS['A'], tai=t, T_DAU=x)[0] - 115., 95., 125., xtol=.1)
    r = phuong_an(*KBS['A'], tai=t, T_DAU=Td)
    put('Td' + nm, Td, 0); put('Td' + nm + 'w', r[5], 1)
_g = xk, MWk; xk, MWk = xkE, MWkE
Td = brentq(lambda x: phuong_an(*KBS['E'], T_DAU=x)[0] - 115., 95., 125., xtol=.1)
put('TdE', Td, 0); put('TdEw', phuong_an(*KBS['E'], T_DAU=Td)[5], 1)
xk, MWk = _g
# F, G: trấu trong lò vít 450 độC (Yu 2016, đọc trên biểu đồ, nguyên liệu 16,7% ẩm; Bhurse & Chaurasia 2025, nguyên liệu sấy khô);
# tỷ lệ nước phản ứng / chất hữu cơ lấy như trường hợp E
r_nE = YE['npu'] / (YE['npu'] + YE['hc'])
YTV = {'Yu': (39. / (100 - 16.7), 12.5 / (100 - 16.7)), 'Bh': (.42, .31)}
X_TRAU = .86                                 # độ chuyển hóa theo động học viên trấu (Wibowo 2025), kiểm tra lại trong tinh_lo.py
YTV['Th'] = (1 - X_TRAU * (1 - YE['than']), X_TRAU * YE['khi'])
_g = xk, MWk; xk, MWk = xkE, MWkE
for k, (yc, yg) in YTV.items():
    yl = 1 - yc - yg
    r = phuong_an(yg * m_kho, m_am + yl * r_nE * m_kho, yl * (1 - r_nE) * m_kho, T_DAU=Td)
    put('T' + k + 'than', 100 * yc, 0); put('T' + k + 'khi', 100 * yg, 0); put('T' + k + 'long', 100 * yl, 0)
    put('T' + k + 'mmot', r[2], 2); put('T' + k + 'mhai', r[3], 2); put('T' + k + 'w', r[5], 1); put('T' + k + 'mthan', yc * m_kho, 2)
r = phuong_an(*KBS['E'], T_DAU=Td); put('TAbmmot', r[2], 2); put('TAbmhai', r[3], 2)
xk, MWk = _g
# khoảng nước phản ứng đo được của gỗ thông: 500 độC, tầng sôi (Iisa 2016) và lò vít (Kim 2014)
NPU_TS = (66.8 * .211 - 2.9) / (100 - 2.9)
NPU_TV = (59.8 * .38 - 7.5) / (100 - 7.5)
put('Ntso', 100 * NPU_TS); put('Ntvit', 100 * NPU_TV)
for nm, v in (('so', NPU_TS), ('vit', NPU_TV)):
    F_ = (m_khi, m_am + v * m_kho, (Y_npu + Y_hc - v) * m_kho)
    r = phuong_an(*F_); put('N' + nm + 'mmot', r[2], 2); put('N' + nm + 'mhai', r[3], 2); put('N' + nm + 'w', r[5], 1)
    F_ = dong(*F_)
    a1, q_, _, _ = ngung(F_, T_VAO, T_1, lambda s: T_DAU + 2.5 - 5 * s, h_dau, .18e-3, di1, do1, Lg1, n1, 300.)
    v1_ = flash(F_, T_1 + K0)[0]
    a2, q2_, _, _ = ngung(v1_, T_1, T_2, lambda s: TW2 - (TW2 - TW1) * s, h_nuoc, RF_N, di2, do2, Lg2, n2, 1500.)
    put('N' + nm + 'Amot', a1, 2); put('N' + nm + 'Ahai', a2, 2)
    # cacbon mà chất hữu cơ phải chứa để cân bằng cacbon khép kín
    hc_ = (Y_npu + Y_hc - v) * m_kho
    put('N' + nm + 'C', 100 * (C_sk - C_than - C_khi) / hc_, 0)
# độ nhạy của diện tích ngưng tụ theo nhiệt trở bám bẩn và hệ số tỏa nhiệt màng lỏng
def _A(rf, hm1, hm2):
    global RF_HAC
    g_, RF_HAC = RF_HAC, rf
    a = ngung(F0, T_VAO, T_1, lambda s: T_DAU + 2.5 - 5 * s, h_dau, .18e-3, di1, do1, Lg1, n1, hm1)[0]
    b = ngung(V1, T_1, T_2, lambda s: TW2 - (TW2 - TW1) * s, h_nuoc, RF_N, di2, do2, Lg2, n2, hm2)[0]
    RF_HAC = g_
    return a, b
a, b = _A(4e-3, 150., 750.)                               # bất lợi: bám bẩn gấp đôi, màng lỏng còn một nửa
put('AXaumot', a, 2); put('AXauhai', b, 2)
put('etaEa', 100 * (1 - math.exp(-.032 * A_esp / V_esp)), 1)
with open(os.path.join(OUT, 'Du_lieu', 'thu_hoi.dat'), 'w') as fo:
    fo.write('T eta matnuoc\n')
    for T in range(20, 71, 5):
        V, L = flash(V1, T + K0)
        fo.write(f'{T} {100*(m1+kg(L))/m_long:.2f} {V[iW]*MW[iW]:.3f}\n')
# độ nhạy theo tỷ lệ oligome + levoglucosan trong phần hữu cơ
HC0 = list(HC)
for dlt, nm in ((-.10, 'Thap'), (.10, 'Cao')):
    s_n = .37 + dlt
    HC = [(k, w * (s_n / .37 if k in ('levoglucosan', 'oligome') else (1 - s_n) / .63)) for k, w in HC0]
    Va, La = flash(dong(m_khi, m_nuoc, m_hc), T_1 + K0)
    put('Nhay' + nm, kg(La), 2); put('NhayQ' + nm, (H_dong(dong(m_khi, m_nuoc, m_hc), 0 * F0, T_VAO + K0) - H_dong(Va, La, T_1 + K0)), 0)
    del M['NhayQ' + nm]
HC = HC0

# ===================== XUẤT MACRO =====================
G = lambda i, L: L[ten.index(i)] * MW[ten.index(i)]
put('mbm', m_bm, 2); put('mkho', m_kho, 2); put('mam', m_am, 2); put('mthan', m_than, 2); put('mkhi', m_khi, 2)
put('mnpu', m_npu, 2); put('mhc', m_hc, 2); put('mnuoc', m_nuoc, 2); put('mlong', m_long, 2)
put('ngthan', m_than * 24, 0); put('ngkhi', m_khi * 24, 0); put('nglong', m_long * 24, 0); put('ngnuoc', m_nuoc * 24, 0); put('nghc', m_hc * 24, 0)
# kiểm tra độc lập: tổng C, H, O còn lại cho pha nước so với khối lượng pha nước (kg trên 100 kg viên nén)
_wk = np.array([(xk * v).sum() for v in ([12.011, 12.011, 12.011, 0], [0, 0, 4.032, 2.016], [31.998, 15.999, 0, 0])]) / (xk * _MK).sum()
_vao = np.array([47.5, 5.3 + 7 * 2.016 / 18.015, 36.4 + 7 * 15.999 / 18.015])
m_pn_nt = float((_vao - y_than * np.array([THAN_CH[k] for k in 'CHO']) - y_huuco * np.array([OIL_CH[k] for k in 'CHO']) - y_khi * _wk).sum())
put('mpnnt', m_pn_nt, 1); put('mpnlech', 100 * (1 - m_pn_nt / y_nuoc_pha), 0); put('Cpn', C_pn, 1); put('Chcdo', 100 * (y_huuco * OIL_CH['C'] + C_pn) / (y_huuco * (1 - w_OP) + hc_pn), 0); put('hcpn', hc_pn, 1); put('wAPD', 100 * w_APD); put('Ythan', 100 * Y_than); put('Ykhi', 100 * Y_khi); put('Ynpu', 100 * Y_npu); put('Yhc', 100 * Y_hc); put('mmotba', m1, 3); put('mhaiba', m2, 3); put('mlongba', m_long, 3);
put('ybthan', y_than); put('ybpn', y_nuoc_pha); put('ybhc', y_huuco); put('ybkhi', y_khi); put('wAP', 100 * w_AP)
put('tylelong', 100 * m_long / m_bm)
for k in YD: put('YD' + k, 100 * YD[k])
put('mDthan', YD['than'] * m_kho, 2)
for k in YE: put('YE' + k, 100 * YE[k])
put('mEthan', YE['than'] * m_kho, 2); put('mEkhi', YE['khi'] * m_kho, 2)
for k, nm in zip(xkE, ('COhai', 'CO', 'CHbon')): put('xE' + nm, 100 * k)
for i, nme in enumerate(['xCOhai', 'xCO', 'xCHbon', 'xHhai']): put(nme, 100 * xk[i])
put('MWk', MWk * 1000); put('mtong', kg(F0), 2); put('ntong', F0.sum() / 1000, 3)
put('Vvao', Vdot(F0, T_VAO + K0) * 3600); put('Vvaol', Vdot(F0, T_VAO + K0) * 1000); put('Vesp', V_esp * 3600); put('Vko', V_ko * 3600, 2); put('Vkol', V_ko * 1000, 2)
put('Tdhc', Td_hc, 0); put('Tdnhe', Td_nhe, 0); put('Tdnuoc', Td_nuoc, 0); put('yW', 100 * yW1)
put('mmot', m1, 2); put('mhai', m2, 2); put('ngmot', m1 * 24, 0); put('nghai', m2 * 24, 0)
put('wmot', 100 * G('water', L1) / m1); put('whai', 100 * G('water', L2) / m2)
put('axhai', 100 * G('acetic acid', L2) / m2); put('nuocmot', G('water', L1), 2); put('nuochai', G('water', L2), 2)
put('matnuoc', V2[iW] * MW[iW], 2); put('mathc', kg(V2, nK + 1), 2); put('mra', kg(V2), 2); put('hcmot', m1 - G('water', L1), 2); put('hchai', m2 - G('water', L2), 2)
put('etathu', 100 * (m1 + m2) / m_long); put('mVmot', kg(V1), 2)
put('Qmot', Q1 / 1000, 2); put('Qhai', Q2 / 1000, 2); put('Qtong', (Q1 + Q2) / 1000, 2); put('Qmoth', Q1h / 1000, 2); put('Qmota', (Q1 - Q1h) / 1000, 2)
put('Qhaih', Q2h / 1000, 2); put('Qhaia', (Q2 - Q2h) / 1000, 2); put('tyan', 100 * (Q2 - Q2h) / Q2, 0); put('Qrieng', (Q1 + Q2) * 3.6 / m_long, 0)
put('Amot', A1, 2); put('Amotc', A1c, 2); put('dumot', 100 * (A1c / A1 - 1), 0); put('Umot', U1); put('Ahai', A2, 2); put('Ahaic', A2c, 2); put('duhai', 100 * (A2c / A2 - 1), 0); put('Uhai', U2)
put('Umotd', tr1[0][2]); put('Umotc', tr1[-1][2]); put('Uhaid', tr2[0][2]); put('Uhaic', tr2[-1][2]); put('Uhaimax', max(r[2] for r in tr2))
put('nmot', str(n1)); put('nhai', str(n2)); put('vmot', v1, 2); put('Remot', Re1, 0); put('vhai', v2, 2); put('Rehai', Re2, 0)
put('hgmot', h_khi(F0, 560., di1, Lg1, n1)[0]); put('hghai', h_khi(V1, 345., di2, Lg2, n2)[0])
put('Twmin', min(r[1] for r in tr1), 0); put('Twmax', tw_max, 0); put('gian', gian, 2); put('snhiet', s_nhiet, 0); put('Tong', T_ong, 0)
put('Dxy', D_xy * 1000, 0); put('axy', axy * 1000); put('bxy', bxy * 1000); put('Hxy', 4 * D_xy * 1000, 0); put('hxy', 1.5 * D_xy * 1000); put('Dexy', D_xy * 500); put('Bxy', .375 * D_xy * 1000)
put('vxy', v_xy); put('dnam', d50 * 1e6, 1); put('dpxy', dp_xy, 0); put('etamuoi', 100 / (1 + (d50 * 1e6 / 10) ** 2)); put('etanam', 100 / (1 + (d50 * 1e6 / 5) ** 2)); put('Vxy', Vc * 1000, 2); put('rhoxy', rhoc, 3); put('muxy', muc * 1e5, 2)
put('Aesp', A_esp, 3); put('etaesp', 100 * eta_esp, 1); put('etaespt', 100 * eta_esp2, 1); put('vesp', v_esp, 2); put('SCA', A_esp / V_esp, 0); put('Ec', E_c / 1e6, 2); put('Vc', V_c / 1000, 1); put('tesp', L_esp / v_esp)
put('vko', v_ko, 2); put('Dkomin', D_ko_min * 1000, 0); put('vkot', v_kot, 3); put('rhoG', rhoG, 2); put('vnong', v50n); put('vlanh', v50l)
put('dpmot', dp1, 1); put('dphai', dp2, 1); put('dpong', dpo, 0); put('dpsach', dp_sach, 0); put('dpquat', dp_quat, 0); put('Pquat', P_quat, 0)
put('qong', q_ong, 0); put('dTong', dT_ong, 0); put('Tvo', T_vo, 0); put('Ckh', C_kh, 2)
put('Vdn', V_dn * 1000, 0); put('Vpn', V_pn * 1000, 0); put('mdau', m_dau * 3600, 0); put('Vdau', m_dau * 3600 / 850, 2); put('mw', mw * 3600, 0)
put('LHVkg', LHV_kg); put('LHVm', LHV_m3); put('Pkhi', P_khi, 1); put('Qnpa', Qnp1); put('Qnpb', Qnp2); put('Qam', Qam, 2); put('Qcan', Qnp2 + Qam, 1); put('tylenl', 100 * P_khi / (Qnp2 + Qam), 0); put('etacan', 100 * (Qnp2 + Qam) / P_khi, 0); put('LFL', 100 * lfl / 100, 1)
put('smot', s1, 2); put('hdau', h_dau, 0); put('hnuoc', h_nuoc, 0); put('Redau', Re_dau, 0); put('Renuoc', Re_nuoc, 0)
put('klmot', kl1, 0); put('klhai', kl2, 0); put('klesp', klesp, 0); put('klko', klko, 0)
kdn, kpn = tamV(.5, .003), tamV(1.2, .003)
put('kldn', kdn, 0); put('klpn', kpn, 0); put('kltong', kl1 + kl2 + klesp + klko + klx + kdn + kpn + 60, 0)
# COD thải tương đương
COD_450 = 703 + (450 - 400) / 150 * (556 - 703)      # g/L, nội suy 450 độC (van der Wijst 2021)
put('CODng', m2 * 24 / 1030 * COD_450, 0); put('CODkl', COD_450, 0)
with open(os.path.join(OUT, 'So_lieu_tinh_toan.tex'), 'w', encoding='utf-8') as fo:
    fo.write('%% TỆP TỰ SINH bởi Tinh_toan/tinh_toan.py - không sửa tay\n')
    fo.writelines(f'\\newcommand{{\\s{k}}}{{{v}}}\n' for k, v in M.items())
with open(os.path.join(OUT, 'So_lieu_tinh_toan.tex'), 'a', encoding='utf-8') as fo:     # số thuần cho đồ thị
    for k, v in (('Tdhc', Td_hc), ('Tdnuoc', Td_nuoc), ('dnam', d50 * 1e6), ('Aesp', A_esp), ('Vesp', V_esp)):
        fo.write(f'\\newcommand{{\\giatri{k}}}{{{v:.5g}}}\n')
# bảng thành phần các dòng
with open(os.path.join(OUT, 'Du_lieu', 'bang_dong.tex'), 'w', encoding='utf-8') as fo:
    TEN = {'carbon dioxide': r'\ce{CO2}', 'carbon monoxide': r'\ce{CO}', 'methane': r'\ce{CH4}', 'hydrogen': r'\ce{H2}', 'nitrogen': r'\ce{N2}',
           'water': 'Nước', 'acetic acid': 'Axit axetic', 'hydroxyacetone': 'Hydroxyaxeton', 'methanol': 'Metanol', 'furfural': 'Furfural', 'phenol': 'Phenol',
           'm-cresol': r'\textit{m}-Cresol', 'guaiacol': 'Guaiacol', 'levoglucosan': 'Levoglucosan', 'oligome': 'Oligome lignin'}
    def dongb(nm, a): fo.write(nm + ''.join(' & ' + (vn(x, 3) if x > 5e-4 else '--') for x in a) + r' \\' + '\n')
    al = [F0, L1, V1, L2, V2]
    for i, k in enumerate(ten):
        if k in TEN: dongb(TEN[k], [a[i] * MW[i] for a in al])
    fo.write('\\midrule\n'); dongb('\\textbf{Tổng}', [kg(a) for a in al])
# ===================== TỰ KIỂM TRA =====================
assert abs(m_than + m_khi + m_long - m_bm) < 1e-9
assert abs(kg(F0) - kg(L1) - kg(L2) - kg(V2)) < 1e-9
assert abs(q1 - Q1) / Q1 < 1e-6 and abs(q2 - Q2) / Q2 < 1e-6
assert A1c > A1 and A2c > A2
if __name__ == '__main__':
    for k, v in M.items(): print(f'{k:10s} {v}', end=' | ')
