# -*- coding: utf-8 -*-
"""Tính toán lò nhiệt phân vít tải gia nhiệt gián tiếp, 300 kg sinh khối/ngày đêm.

Chạy:  python tinh_lo.py   (tự gọi tinh_toan.py trước để lấy cân bằng vật chất)
Kết quả: ../So_lieu_lo.tex (macro \\z...) và ../Du_lieu/lo_*.dat
"""
import math, os
import numpy as np
from scipy.optimize import brentq
import tinh_toan as tt
from tinh_toan import vn, OUT, R, K0, P0

SB = 5.670e-8
g = 9.81
M = {}


def put(name, x, n=1):
    assert name.isalpha() and name not in M, name
    M[name] = x if isinstance(x, str) else vn(x, n)


def ghi(ten, dau, hang):
    with open(os.path.join(OUT, 'Du_lieu', ten), 'w') as fo:
        fo.write(dau + '\n')
        for h in hang:
            fo.write(' '.join(f'{v:.5g}' for v in h) + '\n')


# ===================== 1. ĐẦU VÀO =====================
RHO_SK = 143.0             # kg/m3, mùn cưa thông 10% ẩm, đổ đống (Stasiak 2019)
RHO_THAN = 143.0 * tt.Y_than / .80   # kg/m3, co ngót thể tích 20% (chọn)
T0, T_LO = 25.0, 450.0
Q_NP = 1.60e6              # J/kg khô, nhiệt nhiệt phân tổng, cận trên của dải đo ở 500-550 độC (Yang 2013)
H_NUOC = tt.H_NUOC         # J/kg, nước lỏng 20 độC -> hơi 450 độC
CP_GO = 1500.0             # J/kgK (Phạm Duy Vũ)
cp_than = lambda T: 1390 + .36 * T
# động học ba cấu tử (Basu 2013, Bảng 5.4): tỷ lệ phần bốc, A (1/s), E (J/mol)
DH = {'c': (.50, 3.9e11, 166.4e3), 'h': (.30, 1.45e9, 123.7e3), 'l': (.20, 1.2e8, 141.3e3)}
kpu = lambda k, T: DH[k][1] * math.exp(-DH[k][2] / (R * T))

# ----- hình học ống lò và vít -----
D_ng, day = .2191, .008    # ống DN200, 310S
D_tr = D_ng - 2 * day
d_truc, day_truc = .076, .008
D_vit, buoc, day_canh = .188, .140, .004
L_A, L_B = 2.20, 0.80      # m, vùng A (khói ngược chiều) và vùng B (khói cùng chiều)
L_gn = L_A + L_B
FILL = .30                 # hệ số điền đầy tại cửa vào (thực hành 15-45%)
ETA_VT = .70               # hiệu suất vận chuyển thể tích (60-80% với bước vít ngắn)
F_tt = math.pi / 4 * (D_tr ** 2 - d_truc ** 2)
khe = (D_tr - D_vit) / 2

m_kho, m_am, Y_c = tt.m_kho, tt.m_am, tt.Y_than
V_sk = tt.m_bm / RHO_SK                      # m3/h
u_r = V_sk / (F_tt * FILL)                   # m/h, vận tốc dọc trục
n_vit = u_r / 60 / ((buoc - day_canh) * ETA_VT)   # vòng/phút
tau = L_gn / u_r * 60                        # phút
# diện tích hữu ích qua hai nửa: đoạn tròn chứa liệu
A_doan = FILL * F_tt
goc = brentq(lambda a: D_tr ** 2 / 4 * (a - math.sin(a) * math.cos(a)) - A_doan, .1, math.pi - .1)  # nửa góc ở tâm
cung, day_cung = D_tr * goc, D_tr * math.sin(goc)

# ===================== 2. TRUYỀN NHIỆT VÁCH - LIỆU =====================
D_HAT, K_LIEU = 3e-3, .12                    # m; W/mK
EPS, F_CHE = .80, .70                        # độ đen; hệ số che khuất của cánh vít
HS_H = 1.0                                   # hệ số nhân dùng để khảo sát độ nhạy
t_cx = 60 / n_vit                            # s, thời gian tiếp xúc = một vòng quay


def h_lieu(Tw, Ts, f=1.0, tai=1.0):
    """Hệ số truyền nhiệt vách-liệu quy về 1 m chiều dài, W/mK. f: tỷ lệ thể tích liệu còn lại."""
    Tm = (Tw + Ts) / 2
    kg_ = .026 * (Tm / 300) ** .8
    h_tx = 4 * kg_ / D_HAT + 4 * SB * EPS * Tm ** 3 / 2         # khe khí tại điểm tiếp xúc
    h_xt = 2 * math.sqrt(K_LIEU * RHO_SK * CP_GO / (math.pi * t_cx / tai))     # vít quay tỷ lệ với tải
    h_w = 1 / (1 / h_tx + 1 / h_xt) * HS_H
    h_bx = HS_H * F_CHE * EPS * SB * (Tw ** 2 + Ts ** 2) * (Tw + Ts)
    a = goc * f ** .45                                          # đoạn tròn nhỏ dần khi liệu co lại
    return h_w * D_tr * a + h_bx * D_tr * math.sin(a), h_w, h_bx


# nhiệt phản ứng + hóa hơi quy cho 1 kg chất bốc, khép kín với Q_NP
T_PU = 330.0                                 # độC, nhiệt độ quy ước của phản ứng (giữa vùng phân hủy)
q_hien = CP_GO * (T_PU - T0) + Y_c * cp_than(690) * (T_LO - T_PU)
H_BOC = (Q_NP - q_hien) / (1 - Y_c)
H_AM = H_NUOC - 4190 * 75

# ===================== 3. PHÍA KHÓI =====================
D_vo = .300                                  # m, đường kính trong vỏ áo khói
B_xoan = .150                                # m, bước tấm dẫn xoắn
khe_k = (D_vo - D_ng) / 2
A_k = khe_k * B_xoan
D_h = 2 * khe_k * B_xoan / (khe_k + B_xoan)
L_xoan = L_A / B_xoan * math.pi * (D_vo + D_ng) / 2
EPS_K, K_CN, DAY_CN, HO = .10, .10, .20, 10.0


def khoi(T):
    """Tính chất khói (T, K): rho, mu, k theo không khí; cp khớp với thành phần khói thật."""
    return 353 / T, 1.716e-5 * (T / 273.15) ** 1.5 * 384 / (T + 111), .0241 * (T / 273.15) ** .82, 1016 + .247 * (T - 273)


NU_GN = False                                # True: lấy số Nusselt tại Re = 4000 theo Gnielinski (để đối chiếu)


def nu_4000(Pr):
    if not NU_GN:
        return .023 * 4000 ** .8 * Pr ** .3                    # khói bị làm nguội: Pr^0,3
    f = (1.82 * math.log10(4000) - 1.64) ** -2
    return f / 8 * 3000 * Pr / (1 + 12.7 * math.sqrt(f / 8) * (Pr ** (2 / 3) - 1))


def h_khoi(m, Tg, Tw):
    rho, mu, k, cp = khoi(Tg)
    Re = m / A_k * D_h / mu; Pr = mu * cp / k
    Nu = max(4.36, .023 * Re ** .8 * Pr ** .3 if Re > 4000 else 4.36 + (nu_4000(Pr) - 4.36) * max(0, (Re - 1000) / 3000))
    Nu *= 1 + 3.5 * D_h / ((D_vo + D_ng) / 2)
    hc = Nu * k / D_h
    hg = EPS_K * SB * (Tg ** 2 + Tw ** 2) * (Tg + Tw)
    hv = EPS * SB * (Tg ** 2 + Tw ** 2) * (Tg + Tw)
    h2 = D_vo / D_ng * hc * hv / (hc + hv)                     # vách ngoài hấp thụ đối lưu rồi bức xạ lại
    return hc + hg + h2, hc, hg, h2, Re


R_cn = math.log((D_vo / 2 + .003 + DAY_CN) / (D_vo / 2 + .003)) / (2 * math.pi * K_CN) + 1 / (HO * 2 * math.pi * (D_vo / 2 + .003 + DAY_CN))
qmat = lambda Tg: (Tg - 303) / R_cn          # W/m


def lo(m_k, Tg0, st, L, chieu=1, N=200, tai=1.0, am=None, luu=None, z0=0.0):
    """Tích phân 1D dọc trục từ trạng thái st = (T, w, X) của liệu.
    chieu = +1: khói ngược chiều (Tg0 là nhiệt độ khói RA); -1: cùng chiều (Tg0 là nhiệt độ khói VÀO)."""
    mk = m_kho * tai / 3600
    w_dau = (m_am if am is None else am) * tai / 3600
    u_ = u_r * tai / 3600
    dz = L / N
    T, w, X = st[0], st[1], dict(st[2])
    Tg = Tg0
    Qh = Qm = 0.
    Tw = (T + Tg) / 2
    for i in range(N):
        Xt = sum(DH[k][0] * X[k] for k in DH)
        ms = mk * (1 - (1 - Y_c) * Xt)
        fv = 1 - Xt * .2
        for _ in range(30):
            hs, hw, hb = h_lieu(Tw, T, fv, tai)
            hk = h_khoi(m_k, Tg, Tw)[0]
            a = hk * math.pi * D_ng
            Tw2 = (a * Tg + hs * T) / (a + hs)
            if abs(Tw2 - Tw) < 1e-3:
                break
            Tw = .4 * Tw + .6 * Tw2
        q = hs * (Tw - T)                                        # W/m
        if luu is not None:
            luu.append((z0 + i * dz, T - K0, Tw - K0, Tg - K0, 100 * Xt, 100 * (1 - w / max(1e-12, w_dau)),
                        q / 1000, 100 * X['h'], 100 * X['c'], 100 * X['l'], hs, hk, hw, hb))
        dQ = q * dz; Qh += dQ; Qm += qmat(Tg) * dz
        Tg += chieu * (dQ + qmat(Tg) * dz) / (m_k * khoi(Tg)[3])
        Tg = min(max(Tg, 290.), 2000.)
        C = ms * (CP_GO * (1 - Xt) + cp_than(T) * Xt) + w * 4190
        if w > 0 and T + dQ / C > 373.15:                         # nung tới 100 độC, phần nhiệt còn lại làm bay hơi ẩm
            dQ -= max(0., C * (373.15 - T)); T = max(T, 373.15)
            dw = min(w, dQ / H_AM); w -= dw; dQ -= dw * H_AM
        ns = 1 if T < 420 else 8                                  # chia nhỏ bước cho phần phản ứng
        for _ in range(ns):
            dt = dz / u_ / ns
            dX = 0
            for k in DH:
                n = 1 - (1 - X[k]) * math.exp(-kpu(k, T) * dt)
                dX += DH[k][0] * (n - X[k]); X[k] = n
            T = min(max(T + (dQ / ns - mk * (1 - Y_c) * dX * H_BOC) / C, 290.), 1500.)
    return (T, w, X), Tg, Qh, Qm


T_A = 440.0                                  # độC, nhiệt độ liệu tại cửa khói vào (cuối vùng A)


def giai(Tv, tai=1.0, luu=None, am=None):
    """Vùng A (0..L_A) khói ngược chiều, vùng B (L_A..L) khói cùng chiều; khói vào ở z = L_A với Tv (độC).
    Tìm lưu lượng khói hai nhánh để liệu đạt T_A cuối vùng A và T_LO cuối vùng B."""
    w0 = (m_am if am is None else am) * tai / 3600
    st0 = (T0 + K0, w0, {k: 0. for k in DH})

    def tra(m):                                               # khói ra để khói vào đúng Tv
        return brentq(lambda t: lo(m, t, st0, L_A, 1, tai=tai, am=am)[1] - Tv - K0, 305., Tv + K0 - 1, xtol=1e-3)
    mA = brentq(lambda m: lo(m, tra(m), st0, L_A, 1, tai=tai, am=am)[0][0] - T_A - K0, .004 * tai, .030 * tai, xtol=1e-7)
    TrA = tra(mA)
    sA, _, QA, QmA = lo(mA, TrA, st0, L_A, 1, tai=tai, am=am, luu=luu)
    fB = lambda m: lo(m, Tv + K0, sA, L_B, -1, N=80, tai=tai, am=am)[0][0] - T_LO - K0
    mB = brentq(fB, .0008, .03, xtol=1e-7)
    sB, TrB, QB, QmB = lo(mB, Tv + K0, sA, L_B, -1, N=80, tai=tai, am=am, luu=luu, z0=L_A)
    m = mA + mB
    return dict(mA=mA, mB=mB, m=m, TrA=TrA, TrB=TrB, Tra=(mA * TrA + mB * TrB) / m, T=sB[0],
                X=sum(DH[k][0] * sB[2][k] for k in DH), XA=sum(DH[k][0] * sA[2][k] for k in DH), Q=QA + QB, QB=QB, Qm=QmA + QmB)


T_KV = 850.0                                 # độC, khói vào áo
prof = []
G0 = giai(T_KV, luu=prof)
mk0, Tra0, Ts, Xc, Q_hd, Q_mat = G0['m'], G0['Tra'], G0['T'], G0['X'], G0['Q'], G0['Qm']
p = np.array(prof)
ghi('lo_doc_truc.dat', 'z T Tw Tg X W q Xh Xc Xl hs hk hw hb', prof[::3])
Tw_max = p[:, 2].max()
i_say = np.argmax(p[:, 5] > 99)
z_say = p[i_say, 0]; z99 = p[np.argmax(p[:, 4] > 99), 0]
z_nua = p[np.argmax(p[:, 4] > 1), 0]
v_gn = (p[np.argmax(p[:, 1] > 400), 1] - p[np.argmax(p[:, 1] > 150), 1]) / (p[np.argmax(p[:, 1] > 400), 0] - p[np.argmax(p[:, 1] > 150), 0]) * u_r / 60
Q_lt = (m_kho * Q_NP + m_am * H_NUOC) / 3.6e6                   # kW

# ===================== 4. CHÁY KHÍ =====================
# nhiên liệu: khí không ngưng (kèm N2, hơi còn lại) + LPG
O2 = {'carbon monoxide': .5, 'methane': 2, 'ethylene': 3, 'ethane': 3.5, 'propane': 5, 'hydrogen': .5}
CO2sp = {'carbon dioxide': 1, 'carbon monoxide': 1, 'methane': 1, 'ethylene': 2, 'ethane': 2, 'propane': 3}
H2Osp = {'methane': 2, 'ethylene': 2, 'ethane': 3, 'propane': 4, 'hydrogen': 1}
n_kkn = tt.m_khi / tt.MWk / 3600             # mol/s
xk = dict(zip(tt.KHI, tt.xk))
o2_k = n_kkn * sum(xk.get(k, 0) * v for k, v in O2.items())
co2_k = n_kkn * sum(xk.get(k, 0) * v for k, v in CO2sp.items())
h2o_k = n_kkn * sum(xk.get(k, 0) * v for k, v in H2Osp.items()) + tt.V2[tt.iW] / 3600
n2_k = tt.N2 / .028014 / 3600
LHV_LPG = 46.0e6                             # J/kg
M_LPG = .051                                 # kg/mol, 50% propan - 50% butan
L0_k = o2_k / .21 * .02885 * 3600            # kg/h, không khí lý thuyết cho KKN
P_kkn = tt.P_khi * 1000                      # W


def san_pham(m_lpg, m_kk):
    """Số mol/s khói: CO2, H2O, O2, N2 (m tính bằng kg/s)."""
    nl = m_lpg / M_LPG; na = m_kk / .02885
    o = na * .21 - o2_k - nl * 5.75
    return np.array([co2_k + 3.5 * nl, h2o_k + 4.5 * nl, o, na * .79 + n2_k])


_ch = ['carbon dioxide', 'water', 'oxygen', 'nitrogen']
_c = {k: tt.Chemical(k) for k in _ch}
_h = {}


def hkhoi(n, T):
    """Entanpi khói so với 25 độC, W; T (K)."""
    s = 0
    for ni, k in zip(n, _ch):
        key = (k, round(T, 1))
        if key not in _h:
            Ts_ = np.linspace(298.15, T, 15)
            _h[key] = np.trapezoid([_c[k].HeatCapacityGas(t) for t in Ts_], Ts_)
        s += ni * _h[key]
    return s


MW4 = np.array([.04401, .018015, .031998, .028014])
MAT_BD = .05                                 # tổn thất buồng đốt, phần của công suất nhiên liệu


def dot(m_khoi, Tv):
    """Lượng LPG và không khí để có m_khoi (kg/s) ở Tv (độC)."""
    m_kkn = (tt.m_khi + tt.N2 + tt.V2[tt.iW] * .018015) / 3600
    f = lambda ml: hkhoi(san_pham(ml, m_khoi - m_kkn - ml), Tv + K0) - (1 - MAT_BD) * (P_kkn + ml * LHV_LPG)
    ml = brentq(f, -1e-4, 2e-3)
    ma = m_khoi - m_kkn - ml
    return ml, ma, san_pham(ml, ma)


m_lpg, m_kk, sp = dot(mk0, T_KV)
P_lpg = m_lpg * LHV_LPG
P_nl = P_kkn + P_lpg
kk_lt = (o2_k + m_lpg / M_LPG * 5.75) / .21 * .02885
lam = m_kk / kk_lt
# nhiệt độ cháy đoạn nhiệt ở lambda = 1,15
spa = san_pham(m_lpg, kk_lt * 1.15)
T_ad = brentq(lambda T: hkhoi(spa, T) - (1 - MAT_BD) * P_nl, 800, 2400) - K0
Q_khoira = hkhoi(sp, Tra0) / 1000            # kW, nhiệt vật lý khói ra khỏi áo
yk = 100 * sp / sp.sum()
O2_kho = 100 * sp[2] / (sp.sum() - sp[1])
eta_lo = Q_hd / P_nl * 100
V_khoi = sp.sum() * .024465 * 3600           # Nm3/h ở 25 độC, 101,3 kPa (QCVN 19:2024)
# sấy nguyên liệu bằng khói thải
W1, W2 = .3391, .10
m_w_say = m_kho * (W1 / (1 - W1) - W2 / (1 - W2))
MAT_SAY = .10                                # tổn thất của máy sấy
Q_say_lt = (1 + MAT_SAY) * (m_w_say * (4.19 * 60 + 2296) + m_kho * 1.5 * 60 + m_am * 4.19 * 60) / 3600   # kW, liệu tới 85 độC
Q_khoi_dung = (hkhoi(sp, Tra0) - hkhoi(sp, 120 + K0)) / 1000
eta_can_say = 100 * Q_say_lt / Q_khoi_dung
# các phương án bù nhiệt
HHV_THAN = tt.THAN_CH['HHV']          # MJ/kg: Yang 2014, quy về độ tro của than mùn cưa
LHV_THAN = HHV_THAN - 2.442 * 9 * tt.THAN_CH['H']
giu = lambda a: sum(a[tt.ten.index(k)] * tt.MW[tt.ten.index(k)] * q for k, q in tt.LHV_CT.items())   # MJ/h
LHV_DN = giu(tt.L1) / tt.kg(tt.L1) - 2.442 * tt.L1[tt.iW] * .018015 / tt.kg(tt.L1)
bu_than = P_lpg / 1e6 / LHV_THAN * 3600
bu_dau = P_lpg / 1e6 / LHV_DN * 3600

# ảnh hưởng nhiệt độ khói vào
rows = []
for Tv in (775, 800, 825, 850, 875, 900, 950):
    try:
        pr = []; r = giai(Tv, luu=pr); ml, _, _ = dot(r['m'], Tv)
        rows.append((Tv, r['m'] * 3600, r['Tra'] - K0, max(x[2] for x in pr), ml * 3600, 100 * r['Q'] / (P_kkn + ml * LHV_LPG)))
    except (ValueError, AssertionError):
        pass
ghi('lo_Tkhoi.dat', 'T mk Tra Tw LPG eta', rows)
# độ nhạy theo hệ số truyền nhiệt vách - liệu
for HS_H, nm in ((.7, 'thap'), (1.3, 'cao')):
    pr = []; r = giai(T_KV, luu=pr)
    put('nhay' + nm + 'mk', r['m'] * 3600, 0); put('nhay' + nm + 'Tw', max(x[2] for x in pr), 0); put('nhay' + nm + 'Tra', r['Tra'] - K0, 0)
    put('nhay' + nm + 'LPG', dot(r['m'], T_KV)[0] * 3600, 2)
HS_H = 1.0
# độ nhạy theo các thông số chọn của lò: tên biến, giá trị thấp, giá trị cao
for ten_, nm, thap_, cao_ in (('K_LIEU', 'K', .08, .20), ('EPS', 'E', .70, .90), ('F_CHE', 'F', .50, .90), ('EPS_K', 'G', .05, .20), ('MAT_BD', 'B', .03, .10)):
    goc_ = globals()[ten_]
    for v_, h_ in ((thap_, 'a'), (cao_, 'b')):
        globals()[ten_] = v_
        pr = []; r = giai(T_KV, luu=pr)
        put('N' + nm + h_ + 'Tw', max(x[2] for x in pr), 0); put('N' + nm + h_ + 'mk', r['m'] * 3600, 0); put('N' + nm + h_ + 'LPG', dot(r['m'], T_KV)[0] * 3600, 2)
    globals()[ten_] = goc_
# các thông số cùng bất lợi: cần hạ nhiệt độ khói vào để vách không vượt 750 độC
goc_ = F_CHE, EPS_K, K_LIEU, EPS
for nm, bo_, Tv_ in (('NX', (.50, .20, .12, .80), T_KV), ('NY', (.50, .20, .12, .80), 820.), ('NZ', (.50, .20, .08, .70), 800.)):
    F_CHE, EPS_K, K_LIEU, EPS = bo_
    pr = []; r = giai(Tv_, luu=pr); Tw_ = max(x[2] for x in pr)
    put(nm + 'Tw', Tw_, 0); put(nm + 'mk', r['m'] * 3600, 0); put(nm + 'LPG', dot(r['m'], Tv_)[0] * 3600, 2)
    assert nm == 'NX' or Tw_ < 750
F_CHE, EPS_K, K_LIEU, EPS = goc_
HS_H = .7; F_CHE, EPS_K, K_LIEU, EPS = .50, .20, .08, .70   # thêm sai số -30% của hệ số vách - liệu
pr = []; r = giai(780., tai=.8, luu=pr); Tw_ = max(x[2] for x in pr); mk_xau = r['m']
put('NWTw', Tw_, 0); put('NWmk', r['m'] * 3600, 0); ml_ = .8 * dot(r['m'] / .8, 780.)[0]; put('NWLPG', ml_ * 3600, 2); put('NWP', (.8 * P_kkn + ml_ * LHV_LPG) / 1000, 0)
assert Tw_ < 750 and .8 * P_kkn + ml_ * LHV_LPG < 18e3
HS_H = 1.0; F_CHE, EPS_K, K_LIEU, EPS = goc_
pr = []; r = giai(820., luu=pr); put('NCTw', max(x[2] for x in pr), 0); put('NCLPG', dot(r['m'], 820.)[0] * 3600, 2)     # thông số cơ sở, khói vào 820 độC
# đối chiếu đối lưu phía khói với công thức Gnielinski tại Re = 4000
NU_GN = True
pr = []; r = giai(T_KV, luu=pr); put('GnTw', max(x[2] for x in pr), 0); put('Gnmk', r['m'] * 3600, 1); put('GnLPG', dot(r['m'], T_KV)[0] * 3600, 2)
NU_GN = False
# tải thay đổi, tốc độ vít tỷ lệ với tải, lưu lượng khói chỉnh để than ra 450 độC
rt = []
for t in (1.25, 1.125, 1.0, .875, .75, .625, .5):
    pr = []; r = giai(T_KV, tai=t, luu=pr)
    rt.append((100 * t, r['m'] * 3600, r['Tra'] - K0, r['Q'] / 1000, 100 * r['X'], max(x[2] for x in pr), tau / t))
ghi('lo_tai.dat', 'tai mk Tra Q X Tw tau', rt[::-1])
for r in rt:
    if r[0] in (50, 75, 125):
        s = {50: 'nam', 75: 'bay', 125: 'muoi'}[int(r[0])]
        put('T' + s + 'mk', r[1], 0); put('T' + s + 'ra', r[2], 0); put('T' + s + 'Q', r[3], 2); put('T' + s + 'Tw', r[5], 0); put('T' + s + 'tau', r[6], 0); put('T' + s + 'X', r[4], 1)
# ảnh hưởng độ ẩm nguyên liệu tới nhiệt cần
ghi('lo_am.dat', 'W Qa Qb', [(100 * w, (m_kho * 1.1e6 + m_kho * w / (1 - w) * H_NUOC) / 3.6e6, (m_kho * 1.6e6 + m_kho * w / (1 - w) * H_NUOC) / 3.6e6) for w in np.linspace(0, .4, 21)])
# điền đầy theo tốc độ vít
ghi('lo_vit.dat', 'n fill tau', [(n, 100 * V_sk / 60 / (F_tt * (buoc - day_canh) * n * ETA_VT), L_gn / ((buoc - day_canh) * n * ETA_VT)) for n in np.linspace(.5, 3, 26)])
# động học: chuyển hóa theo nhiệt độ ở 20 độC/phút và đẳng nhiệt
hang = []; X = {k: 0. for k in DH}; T = 100.
while T < 600:
    r_ = {}
    for k in DH:
        n = 1 - (1 - X[k]) * math.exp(-kpu(k, T + K0) * 5 / (20 / 60)); r_[k] = DH[k][0] * (n - X[k]) / 5 * 100; X[k] = n
    T += 5; hang.append((T, 100 * sum(DH[k][0] * X[k] for k in DH), r_['h'], r_['c'], r_['l'], sum(r_.values())))
ghi('lo_dtg.dat', 'T X rh rc rl r', hang)
hang = []
for t in np.linspace(0, 20, 41):
    hang.append([t] + [100 * (1 - sum(DH[k][0] * math.exp(-kpu(k, T + K0) * t * 60) for k in DH)) for T in (350, 400, 450, 500)])
ghi('lo_dangnhiet.dat', 't a b c d', hang)
T99 = {k: brentq(lambda T: math.exp(-kpu(k, T + K0) * 300) - .01, 150, 600) for k in DH}   # nhiệt độ để đạt 99% trong 5 phút

# hơi lưu trong lò
V_hoi = F_tt * (1 - FILL * .9) * L_gn
t_hoi = V_hoi / tt.Vdot(tt.F0, T_LO + K0)
v_hoi = tt.Vdot(tt.F0, T_LO + K0) / (F_tt * (1 - FILL * .9))
rho_h, mu_h = tt.rho(tt.F0, T_LO + K0), tt.mu(T_LO + K0)
d_cuon = math.sqrt(18 * mu_h * v_hoi / (g * 400))              # hạt than lơ lửng nhỏ nhất theo Stokes (kiểm tra bậc độ lớn)

# ===================== 5. CƠ KHÍ LÒ =====================
RHO_T = 7900.
W_u = lambda D, d: math.pi * (D ** 4 - d ** 4) / (32 * D)      # m3
I_ = lambda D, d: math.pi * (D ** 4 - d ** 4) / 64
L_go = 3.10                                  # m, khoảng cách gối
E_t = 1.33e11                                # Pa, 310S ở ~730 độC
q_ong = math.pi * (D_ng - day) * day * RHO_T * g
q_lieu = FILL * F_tt * RHO_SK * g
d_canh = math.sqrt((math.pi * D_vit) ** 2 + buoc ** 2)
m_canh = (math.pi / 4 * (D_vit ** 2 - d_truc ** 2)) * math.sqrt(1 + (buoc / (math.pi * (D_vit + d_truc) / 2)) ** 2) * day_canh * RHO_T / buoc  # kg/m
q_truc = math.pi * (d_truc - day_truc) * day_truc * RHO_T * g + m_canh * g
M_ong = (q_ong + q_lieu + q_truc) * L_go ** 2 / 8
s_ong = M_ong / W_u(D_ng, D_tr)
M_tr = q_truc * L_go ** 2 / 8
s_tr = M_tr / W_u(d_truc, d_truc - 2 * day_truc)
vong_tr = 5 * q_truc * L_go ** 4 / (384 * E_t * I_(d_truc, d_truc - 2 * day_truc))
vong_ong = 5 * (q_ong + q_lieu + q_truc) * L_go ** 4 / (384 * E_t * I_(D_ng, D_tr))
P_tk = 1e4                                   # Pa, áp thiết kế lò
s_ap = P_tk * D_tr / (2 * day)
# mô men: ma sát liệu + ma sát gối, vòng chèn
m_giu = tt.m_bm * tau / 60 * (1 + Y_c * .9 + .1) / 2
M_ms = .6 * m_giu * g * D_tr / 2
M_goi = .3 * q_truc * L_go * d_truc / 2 + 30
M_lv = M_ms + M_goi
M_gh = 600.0                                 # N.m, ngưỡng cắt
tau_x = M_gh / (2 * W_u(d_truc, d_truc - 2 * day_truc))
s_td = math.sqrt(s_tr ** 2 + 3 * tau_x ** 2)
P_dc = M_gh * 2 * math.pi * n_vit / 60 / .55
ALPHA = 18.5e-6                              # Industeel, 20-800 độC
dL_ong = ALPHA * (p[:, 2].mean() - 25) * (L_gn + .5) * 1000
dL_truc = ALPHA * (p[:, 1].mean() - 25) * (L_gn + .5) * 1000

# ===================== 6. CẤP LIỆU, THÁO THAN =====================
D_cl, d_cl, b_cl, n_cl_f = .0825, .034, .060, .45
V_vong = math.pi / 4 * (D_cl ** 2 - d_cl ** 2) * b_cl * n_cl_f
n_cl = V_sk / 60 / V_vong
V_pheu = tt.m_bm * 8 / RHO_SK / .85          # m3, dự trữ 8 h
V_dem = tt.m_bm * .5 / RHO_SK / .7           # m3, ngăn đệm 30 phút giữa hai van
t_moc = 15.                                  # phút, chu kỳ van kép
# làm nguội than
T_tr = 60.
CP_THAN = 1.39 + .36e-3 * ((T_LO + T_tr) / 2 + K0)              # kJ/(kg K), Basu
Q_ng = tt.m_than / 3600 * CP_THAN * (T_LO - T_tr)                 # kW
U_ng = 20.
dTa, dTb = T_LO - 37, T_tr - 32
dTlm = (dTa - dTb) / math.log(dTa / dTb)
D_ng2 = .1023
A_ng = Q_ng * 1000 / (U_ng * dTlm)
L_ng = A_ng / (math.pi * D_ng2 * .35)
L_ngc = 3.0
assert L_ngc > L_ng
m_nuoc_ng = Q_ng / (4.18 * 5) * 3600
V_than_ng = tt.m_than * 24 / RHO_THAN
# buồng đốt
V_kh_nong = mk0 / khoi(T_KV + K0)[0]
D_bd, L_bd = .36, .70
V_bd = math.pi / 4 * D_bd ** 2 * L_bd
t_bd = V_bd / V_kh_nong
qv_bd = P_nl / V_bd / 1000
v_k = G0['mA'] / khoi((T_KV + Tra0 - K0) / 2 + K0)[0] / A_k
Rek = h_khoi(G0['mA'], (T_KV + K0 + Tra0) / 2, 900)
dp_k = (.04 * L_xoan / D_h + 5) * khoi((T_KV + K0 + Tra0) / 2)[0] * v_k ** 2 / 2
put('NWdp', dp_k * (mk_xau / mk0) ** 2, 0)                      # Pa, trở lực vùng A khi lưu lượng khói lớn nhất
T_vo = 30 + qmat((T_KV + K0 + Tra0) / 2) / (HO * 2 * math.pi * (D_vo / 2 + .003 + DAY_CN))
T_vom = 30 + qmat(T_KV + K0) / (HO * 2 * math.pi * (D_vo / 2 + .003 + DAY_CN))   # tại cửa khói vào
# khối lượng và khởi động
kl_ong = q_ong / g * 3.5; kl_vit = q_truc / g * 3.7
kl_ao = math.pi * D_vo * .003 * RHO_T * (L_gn + .2) + math.pi / 4 * (D_vo ** 2 - D_ng ** 2) * .003 * RHO_T * L_gn / B_xoan
kl_lo = kl_ong + kl_vit + kl_ao + 60 + 110 + 90
E_kd = ((kl_ong + kl_vit + kl_ao) * 560 * 550 + 40 * 1000 * 400) / 3.6e6       # kWh
t_kd = E_kd / 5.0

# ===================== 6b. LÒ CHẠY BẰNG TRẤU =====================
RHO_TRAU = 117.9                             # kg/m3, trấu 9,53% ẩm (Nguyễn Hồng Nam 2020)
Q_YEN_MACH = .78e6                           # J/kg khô, nhiệt nhiệt phân của vỏ yến mạch ở 500 độC (Daugaard & Brown 2003)
_xE = dict(zip(tt.KHI, tt.xkE))


def lo_trau(Yc, Yg, qnp=Q_NP, luu=None):
    """Lò chạy bằng trấu với hiệu suất than Yc, khí Yg (chất khô) và nhiệt nhiệt phân qnp; trả về kết quả lò, vít, công suất khí, LPG (kg/s)."""
    global RHO_SK, Y_c, u_r, t_cx, H_BOC, o2_k, co2_k, h2o_k, n2_k, P_kkn
    giu_lai = RHO_SK, Y_c, u_r, t_cx, H_BOC, o2_k, co2_k, h2o_k, n2_k, P_kkn
    RHO_SK, Y_c = RHO_TRAU, Yc
    u_r = tt.m_bm / RHO_TRAU / (F_tt * FILL)
    n_ = u_r / 60 / ((buoc - day_canh) * ETA_VT); t_cx = 60 / n_
    H_BOC = (qnp - (CP_GO * (T_PU - T0) + Y_c * cp_than(690) * (T_LO - T_PU))) / (1 - Y_c)
    r = giai(T_KV, luu=luu); tau_ = L_gn / u_r * 60
    nk = Yg * m_kho / tt.MWkE / 3600; h_ = tt.V2E[tt.iW]
    P_kkn = nk * sum(_xE[k] * tt.LHV.get(k, 0) for k in tt.KHI) * 1000           # W
    o2_k = nk * sum(_xE.get(k, 0) * v for k, v in O2.items()); co2_k = nk * sum(_xE.get(k, 0) * v for k, v in CO2sp.items())
    h2o_k = nk * sum(_xE.get(k, 0) * v for k, v in H2Osp.items()) + h_ / 3600
    mk_ = (Yg * m_kho + tt.N2 + h_ * .018015) / 3600
    ml = brentq(lambda ml: hkhoi(san_pham(ml, r['m'] - mk_ - ml), T_KV + K0) - (1 - MAT_BD) * (P_kkn + ml * LHV_LPG), -1e-4, 2e-3)
    P_ = P_kkn
    RHO_SK, Y_c, u_r, t_cx, H_BOC, o2_k, co2_k, h2o_k, n2_k, P_kkn = giu_lai
    return r, n_, tau_, P_, ml


profE = []
GE, nE, tauE, P_kE, mlE = lo_trau(tt.YE['than'], tt.YE['khi'], luu=profE)
TwE = max(x[2] for x in profE)
mE_khi = tt.KBS['E'][0]
# hiệu suất của hai lò vít và nhiệt nhiệt phân thấp của vỏ hạt
for k_, a_ in (('Yu', (*tt.YTV['Yu'],)), ('Bh', (*tt.YTV['Bh'],)), ('Oat', (tt.YE['than'], tt.YE['khi'], Q_YEN_MACH))):
    r_, _, _, P_, ml_ = lo_trau(*a_)
    put('Tr' + k_ + 'Q', r_['Q'] / 1000, 2); put('Tr' + k_ + 'P', P_ / 1000, 2); put('Tr' + k_ + 'LPG', ml_ * 3600, 2)
# kiểm tra bằng động học của viên trấu (Wibowo 2025): c, A (1/phút), E (J/mol), bậc phản ứng; bộ thông số khớp ở chế độ gia nhiệt chậm
DHT = {'h': (.15, 8.10e19, 201.1e3, 1.1), 'c': (.20, 3.47e19, 204.1e3, 2.0), 'l': (.17, 6.63e2, 47.9e3, 2.0)}
u_rE = tt.m_bm / RHO_TRAU / (F_tt * FILL)


def x_trau(prof):
    """Độ chuyển hóa (%) từng cấu tử và tổng chất bốc của trấu dọc theo phân bố nhiệt độ prof, điền đầy 0,30."""
    aT = {k: 1. for k in DHT}
    for a_, b_ in zip(prof, prof[1:]):
        dt_ = (b_[0] - a_[0]) / u_rE * 60
        for k, (c_, A_, E_, n_) in DHT.items():
            kt_ = A_ * math.exp(-E_ / (R * (a_[1] + K0))) * dt_
            aT[k] = (aT[k] ** (1 - n_) + (n_ - 1) * kt_) ** (1 / (1 - n_))
    return {k: 100 * (1 - aT[k]) for k in DHT}, 100 * sum(c_[0] * (1 - aT[k]) for k, c_ in DHT.items()) / .52


xk_, X_TR = x_trau(profE)
for k in DHT:
    put('Xt' + k, xk_[k], 0)
put('Xt', X_TR, 0)
assert round(X_TR) == 100 * tt.X_TRAU
# nâng nhiệt độ liệu ra lên 500 độC
goc_ = T_A, T_LO
T_A, T_LO = 490., 500.
pr = []; r_, _, _, _, ml_ = lo_trau(tt.YE['than'], tt.YE['khi'], luu=pr)
put('TnX', x_trau(pr)[1], 0); put('TnTw', max(x[2] for x in pr), 0); put('TnLPG', ml_ * 3600, 2)
T_A, T_LO = goc_
# trường hợp bất lợi: lượng chất bốc thoát ra chỉ bằng X_TRAU lần mức đo
r_, _, _, P_, ml_ = lo_trau(*tt.YTV['Th'])
m_thanT = tt.YTV['Th'][0] * tt.m_kho
put('TtQ', r_['Q'] / 1000, 2); put('TtLPG', ml_ * 3600, 2); put('Ttbocdo', 100 * (1 - tt.YE['than']), 1); put('Tttyle', 100 * (1 - tt.YE['than']) / .6825, 0)
t_ra = lambda m, U: 32 + (T_LO - 32) * math.exp(-U * math.pi * D_ng2 * .35 * L_ngc / (m / 3600 * CP_THAN * 1000))
put('TtTng', t_ra(m_thanT, 20), 0); put('Tttai', 100 * brentq(lambda x: t_ra(x * m_thanT, 20) - T_tr, .5, 1.2), 0); put('Ttthua', 100 * (tt.YTV['Th'][0] / tt.YE['than'] - 1), 0)
m_thanE = tt.YE['than'] * tt.m_kho
Q_ngE = m_thanE / 3600 * CP_THAN * (T_LO - T_tr)
L_ngE = Q_ngE * 1000 / (U_ng * dTlm) / (math.pi * D_ng2 * .35)
assert L_ngc > L_ngE and GE['X'] > .98


def u_nguoi(m_t, rho_t):
    """Hệ số truyền nhiệt vách-than trong S-102 theo mô hình Schlünder: khe khí nối tiếp xuyên nhiệt trong một vòng quay (bước 80 mm, điền đầy 0,30)."""
    n_ = m_t / rho_t / 60 / (math.pi / 4 * (D_ng2 ** 2 - .034 ** 2) * .30 * .080 * ETA_VT)
    Tm = (T_LO + T_tr) / 4 + 17 + K0                          # K, trung bình của than và vách nước
    kg_ = .026 * (Tm / 300) ** .8
    h1 = 4 * kg_ / D_HAT + 2 * SB * EPS * Tm ** 3
    h2 = 2 * math.sqrt(K_LIEU * rho_t * CP_THAN * 1000 * n_ / (math.pi * 60))
    return 1 / (1 / h1 + 1 / h2)


U_tA = u_nguoi(tt.m_than, RHO_THAN); U_tE = u_nguoi(m_thanE, RHO_TRAU * tt.YE['than'] / .80)
put('Ungmc', U_tA, 0); put('Ungtr', U_tE, 0)
T_nE = 32 + (T_LO - 32) * math.exp(-15 * math.pi * D_ng2 * .35 * L_ngc / (m_thanE / 3600 * CP_THAN * 1000))   # than trấu ra khi U chỉ đạt 15
T_nA = 32 + (T_LO - 32) * math.exp(-15 * math.pi * D_ng2 * .35 * L_ngc / (tt.m_than / 3600 * CP_THAN * 1000))
put('TngE', T_nE, 0); put('TngA', T_nA, 0)
tb_trau = dict(nE=nE, tauE=tauE, XE=100 * GE['X'], TwE=TwE, QE=GE['Q'] / 1000, PkE=P_kE / 1000, LPGE=mlE * 3600, PLE=mlE * LHV_LPG / 1000,
               QngE=Q_ngE, LngE=L_ngE, ptE=100 * mlE * LHV_LPG * 3.6e-3 / (m_thanE * 17.2), LHVE=P_kE * 3.6 / 1000 / mE_khi, pheuE=8 * RHO_TRAU / RHO_SK,
               troE=100 * .1483 / tt.YE['than'])

# ===================== 7. CÂN BẰNG NĂNG LƯỢNG TOÀN HỆ =====================
HHV_SK = 18.2 / (1 - tt.AM_VN)                # MJ/kg khô (đo, Yang 2014)
# nhiệt trị cao tính từ thành phần nguyên tố (Channiwala & Parikh 2002), % khô
Ck, Hk, Ok, Ak = [100 * v * (1 - tt.TRO) for v in (tt.UC, tt.UH, tt.UO)] + [100 * tt.TRO]
HHV_CP = .3491 * Ck + 1.1783 * Hk - .1034 * Ok - .0211 * Ak
LHV_CP = HHV_CP - 2.442 * 9 * Hk / 100
LHV_SK = HHV_SK - 2.442 * 9 * Hk / 100       # MJ/kg khô
P_sk = tt.m_kho * LHV_SK / 3.6
P_than = tt.m_than * LHV_THAN / 3.6
P_long = giu(tt.F0) / 3.6                    # kW, tổng theo từng cấu tử
P_du = P_sk - P_than - tt.P_khi - P_long     # kW, phần chưa khép kín
P_skcp = tt.m_kho * LHV_CP / 3.6             # theo tương quan, để đối chiếu
LHV_hc = P_long * 3.6 / tt.m_hc
# cân bằng nguyên tố C, H, O trên chất khô không tro và nhu cầu oxy lý thuyết
CTPT = {'carbon dioxide': (1, 0, 2), 'carbon monoxide': (1, 0, 1), 'methane': (1, 4, 0), 'ethylene': (2, 4, 0), 'ethane': (2, 6, 0), 'propane': (3, 8, 0), 'hydrogen': (0, 2, 0),
        'acetic acid': (2, 4, 2), 'hydroxyacetone': (3, 6, 2), 'methanol': (1, 4, 1), 'furfural': (5, 4, 2), 'phenol': (6, 6, 1), 'm-cresol': (7, 8, 1), 'guaiacol': (7, 8, 2), 'levoglucosan': (6, 10, 5)}
NT = np.array([12.011, 1.008, 15.999])
def nguyen_to(k):
    v = np.array(CTPT[k]) * NT
    return v / v.sum()
_g = sum(x * np.array(CTPT[k]) * NT for x, k in zip(tt.xk, tt.KHI)); w_khi = _g / _g.sum()
w_hco = sum(w * (np.array([.65, .06, .29]) if k == 'oligome' else nguyen_to(k)) for k, w in tt.HC)
CHO_VAO = tt.m_kho * np.array([Ck, Hk, Ok]) / 100
CHO = {'than': tt.m_than * np.array([tt.THAN_CH[k] for k in 'CHO']), 'khi': tt.m_khi * w_khi, 'nuoc': tt.m_npu * np.array([0, 2 * 1.008, 15.999]) / 18.015, 'hc': tt.m_hc * w_hco}
CHO_RA = sum(CHO.values())
KHEP = 100 * CHO_RA / CHO_VAO
nco = lambda e: 32 * (e[0] / 12.011 + e[1] / 4.032 - e[2] / 31.998)      # kg O2/h
KHEP_O2 = 100 * nco(CHO_RA) / nco(CHO_VAO)
ghi('nguyen_to.dat', 'k than khi nuoc hc', [(i + 1, *(100 * CHO[k][i] / CHO_VAO[i] for k in ('than', 'khi', 'nuoc', 'hc'))) for i in range(3)])
# kiểm tra pha nước với số liệu công bố
_o = {k: tt.L2[tt.ten.index(k)] * tt.MW[tt.ten.index(k)] for k, _ in tt.HC}
_e = sum(m * (np.array([.65, .06, .29]) if k == 'oligome' else nguyen_to(k)) for k, m in _o.items())
C_PN = 100 * _e[0] / sum(_o.values()); COD_PN = 1000 * nco(_e) / tt.kg(tt.L2)       # % khô; g/kg
dien = {'vit': .37, 'cap': .18, 'ng': .18, 'quat': .25, 'khoi': .37, 'esp': .15, 'bomdau': .37, 'bomnuoc': .37, 'thap': .18, 'sayong': .80, 'sayesp': .10, 'dk': .20, 'thong': .37, 'maysay': .37, 'bon': .30}
P_dien_dat = sum(dien.values()); P_dien = P_dien_dat * .6

# ===================== 8. PHÂN TÍCH NĂNG LƯỢNG =====================
TE = 298.15                                  # K, nhiệt độ môi trường tính exergy


def hkk(m, T):
    """Entanpi không khí so với 25 độC, W; m (kg/s), T (K)."""
    n = m / .02885
    return hkhoi(np.array([0, 0, .21 * n, .79 * n]), T)


def dot_kk(m_khoi, Tv, Tkk):
    """Như dot() nhưng không khí được sấy nóng tới Tkk (độC)."""
    m_kkn = (tt.m_khi + tt.N2 + tt.V2[tt.iW] * .018015) / 3600
    f = lambda ml: hkhoi(san_pham(ml, m_khoi - m_kkn - ml), Tv + K0) - (1 - MAT_BD) * (P_kkn + ml * LHV_LPG) - hkk(m_khoi - m_kkn - ml, Tkk + K0)
    ml = brentq(f, -1e-4, 2e-3)
    return ml, m_khoi - m_kkn - ml


def exk(n, T):
    """Exergy vật lý của khói, W."""
    s = 0
    for ni, k in zip(n, _ch):
        Ts_ = np.linspace(TE, T, 40)
        c = np.array([_c[k].HeatCapacityGas(t) for t in Ts_])
        s += ni * np.trapezoid(c * (1 - TE / Ts_), Ts_)
    return s


# 8.1 cơ cấu nhiệt hữu ích (theo nhu cầu Q_lt)
Q_am = m_am * H_NUOC / 3.6e6
Q_nung = m_kho * CP_GO * (T_PU - T0) / 3.6e6
Q_pu = m_kho * (1 - Y_c) * H_BOC / 3.6e6
Q_nthan = m_kho * Y_c * cp_than(690) * (T_LO - T_PU) / 3.6e6
assert abs(Q_am + Q_nung + Q_pu + Q_nthan - Q_lt) < 1e-6
# 8.2 các tổn thất của cụm lò
q_khoi, q_vo, q_bd = 100 * Q_khoira * 1000 / P_nl, 100 * Q_mat / P_nl, 100 * MAT_BD
assert abs(eta_lo + q_khoi + q_vo + q_bd - 100) < 3
# 8.3 chiều dài lò, độ ẩm nguyên liệu, chiều dày cách nhiệt
LA0 = L_A
rL = []
for L_A in (1.7, 1.95, 2.2, 2.45, 2.7, 2.95):
    pr = []; r = giai(T_KV, luu=pr); ml = dot(r['m'], T_KV)[0]
    rL.append((L_A + L_B, r['m'] * 3600, r['Tra'] - K0, max(x[2] for x in pr), ml * 3600, 100 * r['Q'] / (P_kkn + ml * LHV_LPG), 100 * r['X'], pr[np.argmax([x[4] > 99 for x in pr])][0]))
L_A = LA0
ghi('lo_dai.dat', 'L mk Tra Tw LPG eta X znn', rL)
rW = []
for w in (.05, .10, .15, .20, .25):
    pr = []; r = giai(T_KV, am=m_kho * w / (1 - w), luu=pr); ml = dot(r['m'], T_KV)[0]
    rW.append((100 * w, r['m'] * 3600, r['Q'] / 1000, max(x[2] for x in pr), ml * 3600, 100 * r['X'], pr[np.argmax([x[5] > 99 for x in pr])][0]))
ghi('lo_amlpg.dat', 'W mk Q Tw LPG X zsay', rW)
Tg_tb = p[:, 3].mean()
rC = []
for d in np.arange(.05, .301, .01):
    r1, r2 = D_vo / 2 + .003, D_vo / 2 + .003 + d
    ql = (Tg_tb - 30) / (math.log(r2 / r1) / (2 * math.pi * K_CN) + 1 / (HO * 2 * math.pi * r2))
    rC.append((d * 1000, ql * L_gn / 1000, 30 + ql / (HO * 2 * math.pi * r2)))
ghi('lo_cn.dat', 'd Q Tvo', rC)
# tỷ lệ bức xạ trong dòng nhiệt vách - liệu
bx = [(r[0], 100 * r[13] * D_tr * math.sin(goc * (1 - r[4] / 500) ** .45) / r[10]) for r in p]
ghi('lo_bucxa.dat', 'z bx tx', [(z, b, 100 - b) for z, b in bx[::3]])
# 8.4 tận dụng nhiệt khói: sấy không khí cháy, sấy nguyên liệu, áo dầu của máy sấy
ETA_LK = .85                                 # hiệu suất lò cấp nhiệt riêng cho phần sấy còn thiếu
T_THAI = 120.0                               # độC, khói thải cuối cùng
Q1k = tt.Q1 / 1000
rK = []
for Tk in np.arange(25., 251., 5.):
    ml, ma = dot_kk(mk0, T_KV, Tk)
    n = san_pham(ml, ma); q = hkk(ma, Tk + K0) / 1000
    con = hkhoi(n, Tra0) / 1000 - q - hkhoi(n, T_THAI + K0) / 1000        # kW còn lại cho máy sấy
    Ts2 = brentq(lambda T: hkhoi(n, T) / 1000 - hkhoi(n, Tra0) / 1000 + q, 300, Tra0 + 1) - K0
    PL = ml * LHV_LPG / 1000
    thA = max(0, Q_say_lt - con); thB = max(0, thA - Q1k)
    rK.append((Tk, ml * 3600, 100 * Q_hd / 1000 / (P_kkn / 1000 + PL), Ts2, q, con, thA, thB, PL + thA / ETA_LK, PL + thB / ETA_LK, PL))
ghi('nl_kk.dat', 'T LPG eta Tk2 q con thA thB PA PB PL', rK)
A_kk = np.array(rK)
i_opt = int(A_kk[:, 9].argmin())
Topt = A_kk[i_opt]
# bộ sấy không khí ở điểm tối ưu
U_KK = 15.0
d1, d2 = Tra0 - K0 - Topt[0], Topt[3] - T0
A_skk = Topt[4] * 1000 / (U_KK * (d1 - d2) / math.log(d1 / d2))
# áo dầu của máy sấy
U_AO, T_BM = 40.0, 70.0                      # W/m2K; độC, nhiệt độ liệu ẩm khi sấy
A_ao = (Topt[6] - Topt[7]) * 1000 / (U_AO * (95 - T_BM))
PA_0 = P_lpg / 1000 + Q_say_lt / ETA_LK
PA_1, PA_2, PA_3 = A_kk[0, 8], A_kk[0, 9], Topt[9]
# 8.5 exergy của cụm lò
PHI = 1.04                                   # tính từ exergy hóa học chuẩn: 0,994 (khí không ngưng), 1,053 (LPG)
Ex_nl = PHI * P_nl / 1000
Ex_v, Ex_r = exk(sp, T_KV + K0) / 1000, exk(sp, Tra0) / 1000
Ex_hi = np.trapezoid(p[:, 6] * (1 - TE / (p[:, 1] + K0)), p[:, 0])
Ex_n = exk(spa, T_ad + K0) / 1000             # khói cháy trước khi pha loãng
Ex_chay, Ex_tn = Ex_nl - Ex_v, Ex_v - Ex_r - Ex_hi
assert Ex_chay > 0 and Ex_tn > 0
# 8.6 toàn hệ thống
P_dn = tt.kg(tt.L1) * LHV_DN / 3.6           # kW, dầu nặng
P_hcn = (giu(tt.L2) + giu(tt.V2)) / 3.6                        # hữu cơ trong pha nước và khí mang theo
eta_LPG = 100 * (P_than + P_dn) / (P_sk + P_lpg / 1000 + P_dien)
eta_than = 100 * (P_than + P_dn - P_lpg / 1000) / (P_sk + P_dien)
LPG_opt = Topt[1]
P_LPGopt = Topt[10]
eta_opt = 100 * (P_than + P_dn) / (P_sk + P_LPGopt + P_dien)
eta_optthan = 100 * (P_than + P_dn - P_LPGopt) / (P_sk + P_dien)
for a, b, c in [('Qam', Q_am, 2), ('Qnung', Q_nung, 2), ('Qpu', Q_pu, 2), ('Qnthan', Q_nthan, 2), ('qkhoi', q_khoi, 0), ('qvo', q_vo, 0), ('qbd', q_bd, 0), ('qdu', 100 - eta_lo - q_khoi - q_vo - q_bd, 1),
                ('Qbdmat', MAT_BD * P_nl / 1000, 2), ('Tkkopt', Topt[0], 0), ('LPGopt', Topt[1], 2), ('etaopt', Topt[2], 0), ('Tksau', Topt[3], 0), ('qkk', Topt[4], 2), ('conopt', Topt[5], 2), ('thAopt', min(Topt[6], Q1k), 2),
                ('PAk', PA_0, 1), ('PAa', PA_1, 1), ('PAb', PA_2, 1), ('PAc', PA_3, 1), ('PAgiam', 100 * (1 - PA_3 / PA_0), 0), ('thAk', A_kk[0, 6], 2), ('Askk', A_skk, 2), ('Aao', A_ao, 2), ('PLopt', P_LPGopt, 1),
                ('Exnl', Ex_nl, 1), ('Exv', Ex_v, 2), ('Exr', Ex_r, 2), ('Exhi', Ex_hi, 2), ('Exchay', Ex_chay, 2), ('Extn', Ex_tn, 2), ('exeta', 100 * Ex_hi / Ex_nl, 0), ('exchay', 100 * Ex_chay / Ex_nl, 0), ('extn', 100 * Ex_tn / Ex_nl, 0), ('exr', 100 * Ex_r / Ex_nl, 0),
                ('Pdn', P_dn, 1), ('Pdu', P_du, 1), ('ptdu', 100 * P_du / P_sk, 0), ('Ptongsp', P_sk - P_du, 1), ('LHVthan', LHV_THAN, 1), ('LHVdn', LHV_DN, 1), ('trothan', 100 * tt.TRO_THAN, 1), ('HHVthan', HHV_THAN, 1), ('khepC', KHEP[0], 0), ('khepH', KHEP[1], 0), ('khepO', KHEP[2], 0), ('khepOhai', KHEP_O2, 0), ('CPN', C_PN, 1), ('CODPL', COD_PN * 1.03, 0), ('CODPN', COD_PN, 0), ('ptspcp', 100 * (P_sk - P_du) / P_skcp, 0), ('HHVcp', HHV_CP, 1), ('HHVlech', 100 * (HHV_CP / HHV_SK - 1), 0), ('pttong', 100 * (P_sk - P_du) / P_sk, 0), ('Pnt', P_sk + P_lpg / 1000 + P_dien - P_than - P_dn - P_hcn - P_du, 1), ('PAlech', PA_2 - PA_3, 1), ('Extnhai', Ex_n, 2), ('exn', 100 * (Ex_nl - Ex_n) / Ex_nl, 0), ('expl', 100 * (Ex_n - Ex_v) / Ex_nl, 0), ('Phcn', P_hcn, 1), ('etaheLPG', eta_LPG, 0), ('etahethan', eta_than, 0), ('etaheopt', eta_opt, 0), ('etaheoptthan', eta_optthan, 0), ('buthanopt', P_LPGopt / LHV_THAN * 3.6, 2), ('butyleopt', 100 * P_LPGopt / LHV_THAN * 3.6 / tt.m_than, 0),
                ('eLPG', P_lpg / 1000 * 24 / .3, 0), ('eLPGopt', P_LPGopt * 24 / .3, 0), ('gLPGopt', Topt[1] * 24 / .3, 0),
                ('Lngan', rL[0][5], 0), ('Ldai', rL[-1][5], 0), ('LnganLPG', rL[0][4], 2), ('LdaiLPG', rL[-1][4], 2), ('LnganTw', rL[0][3], 0), ('LdaiTw', rL[-1][3], 0), ('LnganTra', rL[0][2], 0), ('LdaiTra', rL[-1][2], 0), ('LnganX', rL[0][6], 1), ('Lnganznn', rL[0][7], 2),
                ('Wnam', rW[0][4], 2), ('Whailam', rW[-1][4], 2), ('WhailamTw', rW[-1][3], 0), ('WhailamQ', rW[-1][2], 1), ('Whailamzsay', rW[-1][6], 2),
                ('cnnam', rC[0][1], 2), ('cnnamT', rC[0][2], 0), ('cnmuoi', rC[5][1], 2), ('cnmuoiT', rC[5][2], 0), ('cnhai', rC[15][1], 2), ('cnhaiT', rC[15][2], 0), ('cnba', rC[25][1], 2), ('cnbaT', rC[25][2], 0),
                ('ptxdau', 100 - bx[0][1], 0), ('bxmax', max(b for _, b in bx), 0)]:
    put(a, b, c)

# ===================== XUẤT =====================
for a, b, c in [('rho', RHO_SK, 0), ('rhothan', RHO_THAN, 0), ('Vsk', V_sk * 1000, 1), ('Dtr', D_tr * 1000, 1), ('Ftt', F_tt * 1e4, 1), ('u', u_r, 2), ('n', n_vit, 2), ('tau', tau, 1),
                ('goc', math.degrees(goc) * 2, 0), ('cung', cung * 1000, 0), ('dcung', day_cung * 1000, 0), ('khe', khe * 1000, 1), ('Lgn', L_gn, 2), ('qhien', q_hien / 1e6, 2), ('Hboc', H_BOC / 1e6, 2),
                ('mk', mk0 * 3600, 1), ('Tra', Tra0 - K0, 0), ('TrA', G0['TrA'] - K0, 0), ('TrB', G0['TrB'] - K0, 0), ('mA', G0['mA'] * 3600, 1), ('mB', G0['mB'] * 3600, 1), ('LA', L_A, 2), ('LB', L_B, 2), ('XA', 100 * G0['XA'], 0), ('QB', G0['QB'] / 1000, 2), ('QA', (Q_hd - G0['QB']) / 1000, 2), ('Tw', Tw_max, 0), ('Qhd', Q_hd / 1000, 2), ('Qlt', Q_lt, 2), ('Qmat', Q_mat / 1000, 2), ('X', 100 * Xc, 2), ('zsay', z_say, 2), ('znn', z99, 2), ('zmot', z_nua, 2), ('vgn', v_gn, 0),
                ('qrmax', p[:, 6].max(), 2), ('hsd', p[len(p) // 10, 10], 1), ('hsc', p[-1, 10], 1), ('hwd', p[len(p) // 2, 12], 1), ('hbd', p[len(p) // 10, 13], 1), ('hbc', p[-1, 13], 1), ('hk', p[len(p) // 2, 11], 1),
                ('hc', Rek[1], 1), ('hg', Rek[2], 1), ('hhai', Rek[3], 1), ('Rek', Rek[4], 0), ('vk', v_k, 1), ('Dh', D_h * 1000, 0), ('Lxoan', L_xoan, 1), ('dpk', dp_k, 0), ('Tvo', T_vo, 0), ('Tvom', T_vom, 0), ('cpthan', CP_THAN, 2), ('hbmax', p[:, 13].max(), 0), ('hbdau', p[0, 13], 0), ('ed', P_dien * 24 / .3, 0), ('gLPG', m_lpg * 3600 * 24 / .3, 0), ('Tsmax', p[:, 1].max(), 0), ('zTsmax', p[p[:, 1].argmax(), 0], 1), ('Qct', (tt.Q1 + tt.Q2) / 1000 + Q_ng, 2), ('mct', ((tt.Q1 + tt.Q2) / 1000 + Q_ng) * 3.6 / (4.18 * 5), 2), ('mbh', ((tt.Q1 + tt.Q2) / 1000 + Q_ng) * 3600 / 2430, 1), ('kquydoi', (20.9 - 4) / (20.9 - O2_kho), 2), ('tcx', t_cx, 0),
                ('Lkk', L0_k, 1), ('LPG', m_lpg * 3600, 2), ('LPGng', m_lpg * 3600 * 24, 1), ('Plpg', P_lpg / 1000, 1), ('Pkkn', P_kkn / 1000, 1), ('Pnl', P_nl / 1000, 1), ('mkk', m_kk * 3600, 1), ('lam', lam, 2), ('Tad', T_ad, 0),
                ('yCOhai', yk[0], 1), ('yHhaiO', yk[1], 1), ('yOhai', yk[2], 1), ('yNhai', yk[3], 1), ('Okho', O2_kho, 2), ('Vkhoi', V_khoi, 0), ('Qkra', Q_khoira, 1), ('etalo', eta_lo, 0), ('tykkn', 100 * P_kkn / P_nl, 0),
                ('mwsay', m_w_say, 2), ('Qsay', Q_say_lt, 1), ('Qkd', Q_khoi_dung, 1), ('etasay', eta_can_say, 0), ('buthan', bu_than, 2), ('butyle', 100 * bu_than / tt.m_than, 0), ('budau', bu_dau, 2), ('budautyle', 100 * bu_dau / tt.kg(tt.L1), 0),
                ('thoi', t_hoi, 1), ('vhoi', v_hoi, 2), ('dcuon', d_cuon * 1e6, 0), ('ThC', T99['c'], 0), ('ThH', T99['h'], 0), ('ThL', T99['l'], 0),
                ('song', s_ong / 1e6, 2), ('str', s_tr / 1e6, 2), ('vongtr', vong_tr * 1000, 1), ('vongong', vong_ong * 1000, 1), ('sap', s_ap / 1e6, 2), ('mgiu', m_giu, 1), ('Mms', M_ms, 1), ('Mgoi', M_goi, 0), ('Mlv', M_lv, 0), ('Mgh', M_gh, 0), ('taux', tau_x / 1e6, 1), ('std', s_td / 1e6, 1), ('Pdc', P_dc, 0),
                ('dLong', dL_ong, 0), ('dLtruc', dL_truc, 0), ('qong', q_ong, 0), ('qtruc', q_truc, 0), ('qlieu', q_lieu, 0), ('mcanh', m_canh, 1), ('Mtr', M_tr, 0), ('Mong', M_ong, 0),
                ('Wtr', W_u(d_truc, d_truc - 2 * day_truc) * 1e6, 1), ('Wong', W_u(D_ng, D_tr) * 1e6, 0),
                ('ncl', n_cl, 1), ('Vvong', V_vong * 1e6, 0), ('Vpheu', V_pheu * 1000, 0), ('Vdem', V_dem * 1000, 0), ('Qng', Q_ng, 2), ('dTlm', dTlm, 0), ('Ang', A_ng, 3), ('Lng', L_ng, 2), ('Lngc', L_ngc, 1), ('mnng', m_nuoc_ng, 0), ('Vthan', V_than_ng * 1000, 0),
                ('Vbd', V_bd * 1000, 0), ('tbd', t_bd, 1), ('qvbd', qv_bd, 0), ('Vkn', V_kh_nong * 1000, 0), ('klong', kl_ong, 0), ('klvit', kl_vit, 0), ('klao', kl_ao, 0), ('kllo', kl_lo, 0), ('Ekd', E_kd, 0), ('tkd', t_kd, 1),
                ('HHV', HHV_SK, 1), ('LHVsk', LHV_SK, 1), ('Psk', P_sk, 1), ('Pthan', P_than, 1), ('Plong', P_long, 1), ('LHVhc', LHV_hc, 1), ('Pdat', P_dien_dat, 1), ('Pdien', P_dien, 1), ('Eng', P_dien * 24, 1),
                ('ptthan', 100 * P_than / P_sk, 0), ('ptlong', 100 * P_long / P_sk, 0), ('ptkhi', 100 * tt.P_khi / P_sk, 0)]:
    put(a, b, c)
put('Ldu', L_gn - z99, 2); put('tylpg', 100 * P_lpg / P_nl, 0); put('gtthan', 100 * tt.m_than / tt.m_bm); put('gtkhi', 100 * tt.m_khi / tt.m_bm); put('gtnuoc', 100 * tt.m_nuoc / tt.m_bm); put('gthc', 100 * tt.m_hc / tt.m_bm)
for a, n in [('nE', 1), ('tauE', 1), ('XE', 1), ('TwE', 0), ('QE', 2), ('PkE', 1), ('LPGE', 2), ('PLE', 1), ('QngE', 2), ('LngE', 2), ('ptE', 0), ('LHVE', 1), ('pheuE', 1), ('troE', 0)]:
    put(a, tb_trau[a], n)
for a, b in [('etalob', eta_lo), ('qkhoib', q_khoi), ('qvob', q_vo), ('qbdb', q_bd), ('tykknb', 100 * P_kkn / P_nl), ('tylpgb', 100 * P_lpg / P_nl)]:
    put(a, b, 1)
put('gtQh', (tt.Q1h + tt.Q2h) / 1000, 2); put('gtQa', (tt.Q1 + tt.Q2 - tt.Q1h - tt.Q2h) / 1000, 2); put('gtQtt', P_nl / 1000 - Q_hd / 1000 - Q_khoira, 1)
SO = {'ptthan': 100 * tt.m_than / tt.m_bm, 'ptkhi': 100 * tt.m_khi / tt.m_bm, 'ptnuoc': 100 * tt.m_nuoc / tt.m_bm, 'pthc': 100 * tt.m_hc / tt.m_bm, 'Pkkn': P_kkn / 1000, 'Plpg': P_lpg / 1000,
      'Qhd': Q_hd / 1000, 'Qkra': Q_khoira, 'zLA': L_A, 'n': n_vit, 'zL': L_gn, 'Qam': Q_am, 'Qnung': Q_nung, 'Qpu': Q_pu, 'Qnthan': Q_nthan, 'Tkkopt': Topt[0],
      'exr': 100 * Ex_r / Ex_nl, 'extn': 100 * Ex_tn / Ex_nl, 'exeta': 100 * Ex_hi / Ex_nl, 'exn': 100 * (Ex_nl - Ex_n) / Ex_nl, 'expl': 100 * (Ex_n - Ex_v) / Ex_nl,
      'Psk': P_sk, 'Pdien': P_dien, 'Pthan': P_than, 'Pdn': P_dn, 'Phcn': P_hcn, 'Pdu': P_du, 'goc': math.degrees(goc)}
with open(os.path.join(OUT, 'Du_lieu', 'khi.dat'), 'w') as fo:
    fo.write('k x\n')
    ti_le = dict(zip(('CO2', 'CO', 'CH4', 'H2'), tt.xk))
    for k in ('CO2', 'CO', 'CH4', 'H2'):      # đúng thứ tự nhãn trục trong báo cáo
        fo.write(f'{k} {100 * ti_le[k]:.2f}\n')
with open(os.path.join(OUT, 'Du_lieu', 'co_cau.csv'), 'w', encoding='utf-8') as fo:
    fo.write('k,nuoc,nhe,tg,nang,khi\n')
    w = lambda a, *ks: sum(a[tt.ten.index(k)] * tt.MW[tt.ten.index(k)] for k in ks)
    for nm, a in (('Dầu nặng', tt.L1), ('Pha nước', tt.L2), ('Khí tới buồng đốt', tt.V2)):
        fo.write(f"{nm},{w(a, 'water'):.4f},{w(a, 'acetic acid', 'hydroxyacetone', 'methanol'):.4f},{w(a, 'furfural', 'phenol', 'm-cresol', 'guaiacol'):.4f},{w(a, 'levoglucosan', 'oligome'):.4f},{w(a, *tt.KHI, 'nitrogen'):.4f}\n")
with open(os.path.join(OUT, 'So_lieu_lo.tex'), 'w', encoding='utf-8') as fo:
    fo.write('%% TỆP TỰ SINH bởi Tinh_toan/tinh_lo.py - không sửa tay\n')
    fo.writelines(f'\\newcommand{{\\z{k}}}{{{v}}}\n' for k, v in sorted(M.items()))

with open(os.path.join(OUT, 'So_lieu_lo.tex'), 'a', encoding='utf-8') as fo:      # số thuần cho đồ thị, hình vẽ
    fo.writelines(f'\\newcommand{{\\giatri{k}}}{{{v:.5g}}}\n' for k, v in SO.items())

# ===================== TỰ KIỂM TRA =====================
assert abs(Ts - K0 - T_LO) < .5
assert abs(Q_hd / 1000 - Q_lt) / Q_lt < .05, (Q_hd, Q_lt)
assert abs((mk0 * 1e-3) * 0 + hkhoi(sp, T_KV + K0) - (1 - MAT_BD) * P_nl) < 1
assert Xc > .99 and s_ong < 20e6 and s_td < 80e6
assert abs((sp * MW4).sum() - mk0) / mk0 < .02
if __name__ == '__main__':
    for k, v in M.items(): print(f'{k} {v}', end=' | ')
    print()
    for r in rows: print([round(x, 2) for x in r])
    for r in rt: print([round(x, 2) for x in r])
    for r in rL + rW + rK[::5]: print([round(float(x), 2) for x in r])

# ===================== BẢNG PHỤ LỤC B =====================
def bang(ten_tep, hang):
    with open(os.path.join(OUT, 'Du_lieu', ten_tep), 'w', encoding='utf-8') as fo:
        fo.writelines(' & '.join(h) + r' \\' + '\n' for h in hang)


dau_phay = lambda x, n: f'${x:.{n}f}$'.replace('.', '{,}')
doc = np.loadtxt(os.path.join(OUT, 'Du_lieu', 'lo_doc_truc.dat'), skiprows=1)     # z T Tw Tg X W q ...
bang('bang_lo.tex', [(dau_phay(r[0], 2), *(dau_phay(r[i], 0) for i in (1, 2, 3)), dau_phay(r[5], 0), dau_phay(r[4], 1), dau_phay(r[6], 2))
                     for r in (doc[np.argmin(abs(doc[:, 0] - z))] for z in np.arange(.2, 3.01, .2))])
h = []
for nm, tep in (('E-101', 'cap1.dat'), ('E-102', 'cap2.dat')):
    c = np.loadtxt(os.path.join(OUT, 'Du_lieu', tep), skiprows=1)                 # T Tw U A Tm Z
    for i in (0, 9, 19, 29, 39, 49, 59):
        r = c[i]
        h.append((nm, dau_phay(r[0], 0), dau_phay(r[1], 0), dau_phay(r[4], 1), dau_phay(r[5], 2), dau_phay(r[2], 1), dau_phay(r[3], 2)))
bang('bang_ngung.tex', h)
