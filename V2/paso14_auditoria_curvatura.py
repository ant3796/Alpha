"""Alpha V2 - Step 14: analytic curvature audit (reconstruction).

Fixed C2 quintic, Delta=xi=1. No modifications to previous steps.
Requires numpy, scipy, sympy; matplotlib only with --plots.
Run beside the Step 13 results CSV or pass --reference explicitly.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import sympy as sy
from scipy.optimize import brentq

KC = 26.819100568477552
EPS = np.array([1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4,
                2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2])
BENCH = 1e-4
Z_IN = 2**(-1/6)
PREFIX = 'paso14_auditoria_curvatura'
HERE = Path(__file__).resolve().parent


def ell(k):
    return (256*np.pi**2/(3*k*k))**(1/6)


def transition(z):
    """C(z)=mu/z, C', C'' by chain rule; valid on closed transition."""
    z = np.asarray(z, dtype=float)
    s = z**(-6)-1
    chi = s**3*(10+s*(-15+6*s))
    sp = -6*z**(-7)
    spp = 42*z**(-8)
    cp = 30*s*s*(1-s)**2*sp
    cpp = 60*s*(1-s)*(1-2*s)*sp**2 + 30*s*s*(1-s)**2*spp
    d = z*z-1/z
    dp = 2*z+1/z**2
    dpp = 2-2/z**3
    return (1/z+chi*d, -1/z**2+cp*d+chi*dp,
            2/z**3+cpp*d+2*cp*dp+chi*dpp)


def analytic(y, L):
    """Return f, df/dy, d2f/dy2, Khat, rho_hat, pt_hat, including center."""
    y = np.asarray(y, dtype=float)
    if np.any(~np.isfinite(y)) or np.any(y < 0) or not np.isfinite(L) or L <= 0:
        raise ValueError('Require finite y>=0 and L>0')
    z = y/L
    c, cp, cpp, q, v = [np.empty_like(z) for _ in range(5)]
    core = z <= Z_IN
    ext = z >= 1
    mid = ~(core | ext)
    c[core], cp[core], cpp[core] = z[core]**2, 2*z[core], 2
    q[core], v[core] = 1, 2
    t = z[ext]
    c[ext], cp[ext], cpp[ext] = 1/t, -1/t**2, 2/t**3
    q[ext], v[ext] = t**(-3), -t**(-3)
    t = z[mid]
    c[mid], cp[mid], cpp[mid] = transition(t)
    q[mid], v[mid] = c[mid]/t**2, cp[mid]/t
    f, fp, fpp = 1-c/L, -cp/L**2, -cpp/L**3
    K = (cpp**2+4*v**2+4*q**2)/L**6
    rho, pt = (q+v)/L**3, -(v+cpp/2)/L**3
    return f, fp, fpp, K, rho, pt


def legacy(y, L):
    """Independent expression used by historical steps; cancellation at y~0."""
    y = np.asarray(y, dtype=float)
    x = (L/y)**6
    s = np.clip(x-1, 0, 1)
    chi = 6*s**5-15*s**4+10*s**3
    mu = 1-chi*(1-x**(-0.5))
    return 1-mu/y


def stencil(y, L, h):
    f = lambda t: legacy(t,L)
    a,b,c,d,e = [f(y+j*h) for j in (-2,-1,0,1,2)]
    fp = (a-8*b+8*d-e)/(12*h)
    fpp = (-a+16*b-30*c+16*d-e)/(12*h*h)
    K = fpp**2+4*(fp/y)**2+4*((1-c)/y**2)**2
    return c,fp,fpp,K


def symbolic_audit():
    """Exact rational polynomial and isolation of ALL real stationary roots.

    Q(z)=L^6 Khat. dQ/dz=P(z)/z^67.  P is exact over rationals.
    Interior inclusion uses rational comparisons 2*z^6 > 1 and z < 1.
    Values at algebraic roots are high-precision estimates, not certified
    interval enclosures of Q. Endpoint limits are included separately.
    """
    z = sy.symbols('z')
    s = z**(-6)-1
    chi = 6*s**5-15*s**4+10*s**3
    C = sy.expand((1-chi)/z+chi*z*z)
    Cp, Cpp = sy.diff(C,z), sy.diff(C,z,2)
    Q = sy.expand(Cpp**2+4*(Cp/z)**2+4*(C/z**2)**2)
    num, den = sy.fraction(sy.together(sy.diff(Q,z)))
    P = sy.Poly(num,z,domain=sy.QQ)
    if den != z**67:
        raise RuntimeError(f'Unexpected denominator: {den}')
    intervals = P.intervals(eps=sy.Rational(1,10**24))
    candidates = [dict(kind='inner_join',z=Z_IN,Q=24.0,multiplicity=0,
                       z_lower='2^(-1/6)',z_upper='2^(-1/6)'),
                  dict(kind='outer_join',z=1.0,Q=12.0,multiplicity=0,
                       z_lower='1',z_upper='1')]
    for (a,b),m in intervals:
        if b <= 0 or (b < 1 and 2*b**6 < 1) or a > 1:
            continue
        if not (a > 0 and 2*a**6 > 1 and b < 1):
            raise RuntimeError(f'Stationary interval touches a boundary: {(a,b)}')
        t = (a+b)/2
        value = Q.subs(z,t).evalf(55)
        candidates.append(dict(kind='stationary',z=float(t),Q=float(value),
            multiplicity=int(m),z_lower=str(a),z_upper=str(b)))
    candidates.sort(key=lambda r:r['z'])
    # Independent exact rational checks of the chain-rule implementation.
    samples = [sy.Rational(n,100) for n in range(90,100)]
    numerical = np.array(transition(np.array([float(t) for t in samples])))
    exact = np.array([[float(g.subs(z,t)) for t in samples] for g in (C,Cp,Cpp)])
    chain_error = float(np.max(abs(numerical-exact)/np.maximum(1,abs(exact))))
    return P, candidates, chain_error


def read_reference(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        data = [r for r in csv.DictReader(handle) if r['model']=='Alpha_C2']
    if len(data)!=len(EPS) or set(float(r['epsilon']) for r in data)!=set(EPS):
        raise ValueError('Reference must contain the 13 distinct Alpha Step 13 rows')
    return {float(r['epsilon']):r for r in data}


def save(path, rows):
    with path.open('w',encoding='utf-8',newline='') as handle:
        w = csv.DictWriter(handle,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def gradient_diagnostic(L):
    # Deliberately reproduce the fragile mixed-grid numerical approach.
    y = np.unique(np.r_[np.geomspace(1e-5,6,18000),np.linspace(1e-4,6,22000),
                        np.linspace(.1,2,22000)])
    f = legacy(y,L)
    fp = np.gradient(f,y,edge_order=2)
    fpp = np.gradient(fp,y,edge_order=2)
    K = fpp**2+4*(fp/y)**2+4*((1-f)/y**2)**2
    true = analytic(y,L)[3]
    i = np.argmax(K)
    return dict(K_gradient=float(K[i]), y_gradient=float(y[i]),
                K_analytic_at_gradient_peak=float(true[i]),
                ratio=float(K[i]/true[i])), (y,K,true)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',type=Path,default=HERE/'paso13_comparacion_estructural_resultados.csv')
    ap.add_argument('--output-dir',type=Path,default=HERE)
    ap.add_argument('--plots',action='store_true')
    args = ap.parse_args(); out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    refs=read_reference(args.reference)
    checks=[]; rows=[]; convergence=[]; all_candidates=[]
    def check(label,ok):
        checks.append(dict(check=label,status='PASS' if bool(ok) else 'FAIL'))
    P,candidates,chain_error=symbolic_audit()
    best=max(candidates,key=lambda r:r['Q'])
    check('symbolic derivative polynomial degree',P.degree()==60)
    check('five interior stationary roots isolated',sum(r['kind']=='stationary' for r in candidates)==5)
    check('chain rule vs exact rational derivatives',chain_error<1e-10)
    check('global candidate interior and above core/exterior',best['kind']=='stationary' and best['Q']>24)
    joins = [np.max(abs(np.array(transition(Z_IN))-np.array([Z_IN**2,2*Z_IN,2]))),
             np.max(abs(np.array(transition(1.0))-np.array([1.,-1.,2.])))]
    check('C2 inner join',joins[0]<1e-10)
    check('C2 outer join',joins[1]<1e-10)
    print('ALPHA V2 | STEP 14 | ANALYTIC CURVATURE AUDIT',flush=True)
    print(f'Polynomial degree={P.degree()} | stationary roots in transition=5 expected | chain relative error={chain_error:.3e}')
    for eps in EPS:
        k=KC*(1+eps); L=ell(k); ref=refs[float(eps)]
        lo,hi=L*Z_IN,L
        y=np.linspace(lo+3e-4,hi-3e-4,20000)
        a=analytic(y,L); st=stencil(y,L,1e-4)
        errors=[float(np.max(abs(st[j]-a[j]))/max(1,float(np.max(abs(a[j]))))) for j in range(4)]
        km=best['Q']/L**6; ym=best['z']*L
        for r in candidates:
            all_candidates.append(dict(epsilon=float(eps),**r,y=L*r['z'],K_hat=r['Q']/L**6))
        # The center/exterior exact pieces, including y=0, are checked separately.
        yc=np.r_[0.,np.geomspace(1e-12,lo,1000)]
        ye=np.geomspace(hi,100,1000)
        core=analytic(yc,L); ext=analytic(ye,L)
        fc,fp,fpp,Kc,rho,pt=core
        check(f'{eps:g}: core exact and regular',np.allclose(Kc,24/L**6,rtol=1e-12) and np.allclose(fc,1-yc**2/L**3,atol=1e-14) and np.allclose(rho,3/L**3) and np.allclose(pt,-rho))
        check(f'{eps:g}: exterior Schwarzschild and vacuum',np.allclose(ext[0],1-1/ye,atol=1e-14,rtol=0) and np.allclose(ext[3],12/ye**6,rtol=1e-12) and np.max(abs(ext[4]))<1e-12 and np.max(abs(ext[5]))<1e-12)
        check(f'{eps:g}: original metric equivalence',errors[0]<1e-12)
        check(f'{eps:g}: stencil derivative agreement',errors[1]<1e-5 and errors[2]<1e-5 and errors[3]<2e-5)
        check(f'{eps:g}: Step 13 curvature regression',np.isclose(km,float(ref['K_max_sampled']),rtol=5e-4,atol=0))
        check(f'{eps:g}: Step 13 peak location',abs(ym-float(ref['y_K_max_sampled']))<2e-5)
        # Recompute roots near the existing bracketing minimum, not fit to root values.
        f=lambda t:float(analytic(t,L)[0]); m=float(ref['y_min'])
        rm=brentq(f,lo,m,xtol=1e-14); rp=brentq(f,m,hi,xtol=1e-14)
        kapm=abs(float(analytic(rm,L)[1])); kapp=abs(float(analytic(rp,L)[1]))
        check(f'{eps:g}: Step 13 horizons and kappa',abs(rm-float(ref['y_minus']))<5e-9 and abs(rp-float(ref['y_plus']))<5e-9 and abs(kapm-float(ref['kappa_minus']))<5e-8 and abs(kapp-float(ref['kappa_plus']))<5e-8)
        check(f'{eps:g}: analytic peak matches isolated candidate',np.isclose(float(analytic(ym,L)[3]),km,rtol=1e-11))
        rho,pt=a[4:6]; nec=rho+pt>=0
        rows.append(dict(epsilon=float(eps),k=k,L_over_rs=L,y_inner=lo,y_outer=hi,
            y_minus=rm,y_plus=rp,kappa_minus=kapm,kappa_plus=kapp,
            K_core=24/L**6,K_exterior_join=12/L**6,K_analytic_max=km,y_analytic_max=ym,
            K_analytic_grid_max=float(np.max(a[3])),K_stencil_grid_max=float(np.max(st[3])),
            K_step13=float(ref['K_max_sampled']),relative_change_step13=km/float(ref['K_max_sampled'])-1,
            f_error=errors[0],fp_error=errors[1],fpp_error=errors[2],K_error=errors[3],
            NEC_t_fraction=float(np.mean(nec)),WEC_fraction=float(np.mean((rho>=0)&nec)),
            DEC_fraction=float(np.mean((rho>=0)&(rho>=abs(pt)))),SEC_fraction=float(np.mean(nec&(pt>=0)))))
        print(f'eps={eps:.1e} | Kmax={km:.9f} | y={ym:.10f} | relative Step13={rows[-1]["relative_change_step13"]:+.3e}',flush=True)
    L=ell(KC*(1+BENCH)); yy=np.linspace(L*Z_IN+.003,L-.003,20000); aa=analytic(yy,L)
    for h in (1e-3,5e-4,2.5e-4,1e-4,5e-5,1e-5):
        st=stencil(yy,L,h)
        convergence.append(dict(h=h,**{name:float(np.max(abs(st[j]-aa[j]))/max(1,float(np.max(abs(aa[j]))))) for j,name in enumerate(('f_error','fp_error','fpp_error','K_error'))}))
    check('stencil convergence before roundoff',convergence[2]['fpp_error']<convergence[0]['fpp_error']/20)
    check('benchmark stencil K relative max error',convergence[3]['K_error']<2e-5)
    grad,plot_data=gradient_diagnostic(L)
    # Diagnostic only: size/location of floating point artifact are grid/platform dependent.
    print('\nBENCHMARK epsilon=1e-4')
    bench=next(r for r in rows if r['epsilon']==BENCH)
    for key in ('K_core','K_exterior_join','K_analytic_max','y_analytic_max','K_step13','relative_change_step13','WEC_fraction'):
        print(f'{key:26s} = {bench[key]:.12e}')
    print('\nSTATIONARY CANDIDATES (z, L^6 Khat)')
    for r in candidates: print(f'{r["kind"]:12s} {r["z"]:.12f} {r["Q"]:.12e}')
    print('\nMIXED GRID GRADIENT DIAGNOSTIC (not an acceptance criterion)')
    for key,value in grad.items(): print(f'{key:36s} = {value:.12e}')
    print('\nCHECKS')
    for r in checks: print(f'{r["status"]} | {r["check"]}')
    passed=sum(r['status']=='PASS' for r in checks)
    print(f'RESULT: {passed}/{len(checks)} '+('PASS' if passed==len(checks) else 'FAIL'))
    for suffix,data in [('resultados',rows),('estacionarios',all_candidates),('convergencia',convergence),('gradient',[grad]),('checks',checks)]:
        path=out/f'{PREFIX}_{suffix}.csv'; save(path,data); print(path)
    (out/f'{PREFIX}_polinomio.txt').write_text(f'z = y/L\nP(z) = {P.as_expr()}\ndQ/dz = P(z)/z**67\n',encoding='utf-8')
    if args.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        y=np.linspace(L*Z_IN,L,10000)
        ax[0,0].plot(y,analytic(y,L)[3],label='Analytic')
        ax[0,0].plot(y[30:-30],stencil(y[30:-30],L,1e-4)[3],'--',label='Five point')
        ax[0,0].scatter([bench['y_analytic_max']],[bench['K_analytic_max']],label='Stationary maximum')
        ax[0,0].set(xlabel='y = r/rs',ylabel='Khat',title='Transition'); ax[0,0].legend()
        g,kg,ka=plot_data
        ax[0,1].loglog(g,np.maximum(kg,1e-30),label='Mixed-grid gradient'); ax[0,1].loglog(g,ka,label='Analytic'); ax[0,1].set(xlabel='y',ylabel='Khat',title='Gradient diagnostic'); ax[0,1].legend()
        for name in ('fp_error','fpp_error','K_error'):
            ax[1,0].loglog([r['h'] for r in convergence],[r[name] for r in convergence],'o-',label=name)
        ax[1,0].set(xlabel='h',ylabel='Normalized max error',title='Stencil convergence'); ax[1,0].legend()
        ax[1,1].semilogx(EPS,[r['K_analytic_max'] for r in rows],label='Analytic stationary maximum'); ax[1,1].semilogx(EPS,[r['K_step13'] for r in rows],'--',label='Step 13'); ax[1,1].set(xlabel='epsilon',ylabel='Khat',title='Regression across sweep'); ax[1,1].legend()
        for a in ax.flat:a.grid(alpha=.25)
        fig.savefig(out/f'{PREFIX}.png',dpi=180); plt.close(fig)
    return 0 if passed==len(checks) else 1


if __name__=='__main__':
    raise SystemExit(main())
