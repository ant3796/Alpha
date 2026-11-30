"""Alpha V2 - Step 13: structural comparison (reconstruction).

Run inside V2, beside paso10_comparacion_modelos_regulares.py.
No previous source or result file is changed. Outputs go to --output-dir.
The common radial comparison window is the Alpha transition at each epsilon.
Full-domain curvature is a sampled estimate, not a certified global bound.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
import paso10_comparacion_modelos_regulares as p10

EPS = np.array([1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4,
                2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2])
BENCH = 1e-4
KC = 26.819100568477552
DELTA = XI = 1.0
H = 1e-4
N = 20000
N_FULL = 60001
Y_MAX = 6.0
MODELS = ('Alpha_C2', 'Hayward', 'Bardeen')
# Critical parameters for the exact Step 10 conventions.
PC = {'Alpha_C2': KC, 'Hayward': np.sqrt(4/27),
      'Bardeen': 2/(3*np.sqrt(3))}
REF = {'param': 26.82178247853440, 'ycrit': 0.9907254840900954,
       'y_minus': 0.9897766417199452, 'y_plus': 0.9916216671680824,
       'width': 0.001845025448137250, 'kappa_minus': 0.07330837265007162,
       'kappa_plus': 0.07121190780575344, 'K_max_sampled': 32331.72277928,
       'exterior_deviation': 0.0}


def parameter(name, eps):
    return PC[name] * (1 + eps if name == 'Alpha_C2' else 1 - eps)


def metric(name, p):
    if name == 'Alpha_C2':
        return lambda y: p10.f_alpha_c2(y, p, DELTA, XI)
    if name == 'Hayward':
        return lambda y: p10.f_hayward(y, p)
    if name == 'Bardeen':
        return lambda y: p10.f_bardeen(y, p)
    raise ValueError(name)


def bounds(k):
    outer = float(p10.alpha_L_over_rs(k))
    return outer / (1 + DELTA)**(1/6), outer


def first(f, y, h):
    return (-f(y+2*h)+8*f(y+h)-8*f(y-h)+f(y-2*h))/(12*h)


def stencil(f, y, h=H):
    fm2, fm1, f0, fp1, fp2 = (f(y-2*h), f(y-h), f(y), f(y+h), f(y+2*h))
    return f0, (fm2-8*fm1+8*fp1-fp2)/(12*h), (-fm2+16*fm1-30*f0+16*fp1-fp2)/(12*h*h)


def minimum(name, p):
    f = metric(name, p)
    if name == 'Alpha_C2':
        lo, hi = bounds(p)
        res = minimize_scalar(f, bounds=(lo, hi), method='bounded',
                              options={'xatol': 1e-14})
        if not res.success:
            raise RuntimeError('Alpha minimum search failed')
        y = float(res.x)
    elif name == 'Hayward':
        y = float((2*p*p)**(1/3))
    else:
        y = float(np.sqrt(2)*p)
    return y, float(f(y))


def curvature(y, f, fp, fpp):
    return fpp*fpp + 4*(fp/y)**2 + 4*((1-f)/(y*y))**2


def energy(y, f, fp, fpp):
    rho = (1-f-y*fp)/(y*y)
    pt = fp/y + fpp/2
    # p_r = -rho exactly for this one-function metric ansatz.
    nec = rho + pt >= 0
    return {'NEC_t_fraction': float(np.mean(nec)),
            'WEC_fraction': float(np.mean((rho >= 0) & nec)),
            'DEC_fraction': float(np.mean((rho >= 0) & (rho >= abs(pt)))),
            'SEC_fraction': float(np.mean(nec & (pt >= 0)))}


def smooth_curvature(name, y, p):
    """Stable analytic curvature for Hayward/Bardeen, including y=0.

    Write f=1-y^2*q; avoid subtracting nearly equal floats at the center.
    """
    if name == 'Hayward':
        d = y**3 + p*p
        q = 1/d
        qp = -3*y*y/d**2
        qpp = -6*y/d**2 + 18*y**4/d**3
    elif name == 'Bardeen':
        d = y*y + p*p
        q = d**(-1.5)
        qp = -3*y*d**(-2.5)
        qpp = -3*d**(-2.5)+15*y*y*d**(-3.5)
    else:
        raise ValueError(name)
    fp_over_y = -2*q-y*qp
    fpp = -2*q-4*y*qp-y*y*qpp
    return fpp*fpp + 4*fp_over_y**2 + 4*q*q


def full_curvature(name, p, y, kw, lo, hi):
    if name == 'Alpha_C2':
        # Exactly known core and exterior; stencil excludes 3h on each join.
        # Also sample the omitted margins with the same stencil crossing the C2 joins.
        f = metric(name, p)
        edge = np.concatenate([np.linspace(lo, lo+3*H, 401),
                               np.linspace(hi-3*H, hi, 401)])
        ke = curvature(edge, *stencil(f, edge))
        a = XI/hi**3
        ys = np.concatenate(([0.0, hi], y, edge))
        ks = np.concatenate(([24*a*a, 12/hi**6], kw, ke))
        method = 'analytic_core_exterior+5point_transition'
    else:
        ys = np.unique(np.concatenate((np.linspace(0, Y_MAX, N_FULL), y)))
        ks = smooth_curvature(name, ys, p)
        method = 'analytic_stable_sampled_0_to_6'
    if not np.all(np.isfinite(ks)):
        raise RuntimeError(f'Nonfinite curvature: {name}')
    i = int(np.argmax(ks))
    return float(ks[i]), float(ys[i]), method


def analyze(name, eps, ycrit, fcrit):
    p = parameter(name, eps)
    f = metric(name, p)
    ym, fm = minimum(name, p)
    if not fm < 0:
        raise RuntimeError(f'No trapped minimum: {name}, {eps}')
    left = brentq(f, 1e-4, ym, xtol=1e-14)
    right = brentq(f, ym, 6.0, xtol=1e-14)
    sm = float(first(f, left, 1e-6))
    sp = float(first(f, right, 1e-6))
    # Identical radial interval, spacing and stencil for ALL three models.
    lo, hi = bounds(parameter('Alpha_C2', eps))
    y = np.linspace(lo+3*H, hi-3*H, N)
    fv, fp, fpp = stencil(f, y)
    kw = curvature(y, fv, fp, fpp)
    if not np.all(np.isfinite(kw)):
        raise RuntimeError('Nonfinite window curvature')
    i = int(np.argmax(kw))
    kfull, yfull, method = full_curvature(name, p, y, kw, lo, hi)
    ext = np.linspace(hi, 5.0, N)
    dev = float(np.max(abs(f(ext)-(1-1/ext))))
    # Check the bracket, slopes and sampled sign pattern; not a global proof.
    g = np.unique(np.concatenate((np.linspace(1e-4, 6, 30001),
                                  [left, ym, right])))
    vals = f(g)
    outside = (g < left-1e-10) | (g > right+1e-10)
    inside = (g > left+1e-10) & (g < right-1e-10)
    residual = float(max(abs(f(left)), abs(f(right))))
    signs_ok = bool(np.all(vals[outside] >= -1e-10) and np.all(vals[inside] <= 1e-10))
    return dict(model=name, epsilon=float(eps), pcrit=float(PC[name]), param=float(p),
                ycrit=ycrit, fcrit=fcrit, y_min=ym, f_min=fm,
                y_minus=left, y_plus=right, width=right-left,
                slope_minus=sm, slope_plus=sp, kappa_minus=abs(sm), kappa_plus=abs(sp),
                window_inner=lo+3*H, window_outer=hi-3*H,
                window_n=N, stencil_h=H, K_max_window=float(kw[i]),
                y_K_max_window=float(y[i]), K_max_sampled=kfull, y_K_max_sampled=yfull,
                K_full_method=method, **energy(y, fv, fp, fpp),
                exterior_deviation=dev, exterior_from=hi, exterior_to=5.0,
                root_residual=residual, signs_ok=signs_ok)


def fit(rows, key):
    subset = [r for r in rows if 1e-6 <= r['epsilon'] <= 1e-3]
    x = np.log10([r['epsilon'] for r in subset])
    y = np.log10([abs(r[key]) for r in subset])
    slope, offset = np.polyfit(x, y, 1)
    pred = slope*x+offset
    r2 = 1-np.sum((y-pred)**2)/np.sum((y-np.mean(y))**2)
    return dict(model=rows[0]['model'], metric=key, epsilon_min=1e-6,
                epsilon_max=1e-3, n=len(x), exponent=float(slope),
                prefactor=float(10**offset), R2=float(r2))


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for name in MODELS:
        rr = [r for r in rows if r['model'] == name]
        x = [r['epsilon'] for r in rr]
        for a, key, label in zip(ax.flat,
                ('width','kappa_minus','K_max_window','WEC_fraction'),
                ('Width / rs','Kappa minus / Schwarzschild','Khat max (common window)',
                 'WEC fraction (common window)')):
            a.plot(x, [r[key] for r in rr], 'o-', label=name)
            a.set_xscale('log')
            if key != 'WEC_fraction':
                a.set_yscale('log')
            a.set_xlabel('epsilon'); a.set_ylabel(label); a.grid(alpha=.3)
    ax[0,0].legend()
    fig.savefig(out / 'paso13_comparacion_estructural.png', dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument('--plots', action='store_true')
    args = ap.parse_args()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    print('ALPHA V2 | PASO 13 | RECONSTRUCCION')
    print('Common window: Alpha transition, uniform y, 20000 points, h=1e-4, margin=3h')
    print('Equal relative parameter distance is a convention, not an invariant.')
    rows, fits, checks = [], [], []
    def check(name, passed):
        checks.append((name, bool(passed)))
    for name in MODELS:
        yc, fc = minimum(name, PC[name])
        check(f'{name}: critical residual', abs(fc) < 1e-10)
        check(f'{name}: horizonless side', minimum(name, parameter(name, -BENCH))[1] > 0)
        rr = []
        for eps in EPS:
            rr.append(analyze(name, eps, yc, fc))
        rows.extend(rr)
        check(f'{name}: 13 valid horizon pairs', len(rr)==len(EPS) and all(
            r['root_residual'] < 1e-10 and r['signs_ok'] and
            r['slope_minus'] < 0 < r['slope_plus'] and r['width'] > 0 for r in rr))
        check(f'{name}: energy fractions and finite curvature', all(
            all(0 <= r[k] <= 1 for k in ('NEC_t_fraction','WEC_fraction','DEC_fraction','SEC_fraction'))
            and np.isfinite(r['K_max_sampled']) and r['K_max_sampled'] >= 0 for r in rr))
        for key, target, tol in [('width',.5,.02),('kappa_minus',.5,.03),('f_min',1,.02)]:
            ft = fit(rr, key); fits.append(ft)
            check(f'{name}: exponent {key}', abs(ft['exponent']-target)<tol and ft['R2']>.999)
    bench = [r for r in rows if r['epsilon'] == BENCH]
    alpha = bench[0]
    for key, ref in REF.items():
        if key == 'K_max_sampled':
            ok = np.isclose(alpha[key], ref, atol=5, rtol=5e-4)
        elif key in ('ycrit','kappa_minus','kappa_plus'):
            ok = np.isclose(alpha[key], ref, atol=5e-8, rtol=5e-8)
        elif key == 'exterior_deviation':
            ok = alpha[key] < 1e-13
        elif key == 'param':
            ok = np.isclose(alpha[key], ref, atol=1e-12, rtol=1e-12)
        else:
            ok = np.isclose(alpha[key], ref, atol=5e-10, rtol=5e-10)
        check(f'Step 12 regression: {key}', ok)
    check('Alpha: exact exterior sampled, all eps', all(r['exterior_deviation']<1e-13 for r in rows if r['model']=='Alpha_C2'))
    print('\nBENCHMARK epsilon=1e-4')
    print(f"{'model':12} {'y_minus':>12} {'y_plus':>12} {'width':>12} {'kappa-':>12} {'kappa+':>12} {'K_window':>12} {'K_full':>12} {'WEC':>8}")
    for r in bench:
        print(f"{r['model']:12} {r['y_minus']:12.8f} {r['y_plus']:12.8f} {r['width']:12.6e} {r['kappa_minus']:12.6e} {r['kappa_plus']:12.6e} {r['K_max_window']:12.6e} {r['K_max_sampled']:12.6e} {r['WEC_fraction']:8.5f}")
        print(f"  NEC_t={r['NEC_t_fraction']:.6f} DEC={r['DEC_fraction']:.6f} SEC={r['SEC_fraction']:.6f} exterior_dev={r['exterior_deviation']:.6e} y_K_full={r['y_K_max_sampled']:.8f}")
    print('\nNEAR-CRITICAL FITS')
    for ft in fits:
        print(f"{ft['model']:12} {ft['metric']:12} p={ft['exponent']:.8f} R2={ft['R2']:.9f}")
    print('\nCHECKS')
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'} | {name}")
    passed = sum(ok for _,ok in checks)
    print(f'RESULT: {passed}/{len(checks)} '+('PASS' if passed==len(checks) else 'FAIL'))
    for suffix, data in [('resultados', rows), ('ajustes', fits), ('benchmark', bench),
                         ('checks', [dict(check=n, status='PASS' if ok else 'FAIL') for n,ok in checks])]:
        path = out / f'paso13_comparacion_estructural_{suffix}.csv'
        save_csv(path, data); print(path)
    if args.plots:
        plot(rows, out)
    return 0 if passed==len(checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
