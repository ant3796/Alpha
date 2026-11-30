#!/usr/bin/env python3
"""Alpha V2 / Step 16: static comparative benchmark, new reconstruction.
Run: python -u V2/paso16_comparador_definitivo.py --plots
Optional: --reference V2/paso15_optimizacion_transicion_resultados.csv
Dependencies: numpy scipy sympy; matplotlib only with --plots.
All radial lengths are coordinate lengths, not proper distances.
No dynamical, thermodynamic or mass-inflation stability claim.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import platform
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.special import betainc, beta
import sympy as sp

DEFAULT_EPS = np.logspace(-6, -2, 13)
BENCH = 1e-4
CONDITIONS = ('NEC', 'WEC', 'DEC', 'SEC')
MODES = ('equal_parameter', 'equal_depth')
# rounded, published Step 15 benchmark: width, inner slope, global K, WEC, L, violating length
REF = {
    'Alpha_C2_D1': (0.0018450254,0.0733083726,32331.722788,0.74686796,1.026614035,0.028352031),
    'Alpha_C2_D2': (0.0023529652,0.0574036544,26256.482734,0.78464940,1.049781657,0.037825499),
    'Alpha_C2_D4': (0.0028360182,0.0476010298,27699.062335,0.82355628,1.088921492,0.045204273),
    'Alpha_C3_D4': (0.0025970997,0.0520497640,26482.971752,0.79755179,1.099234481,0.052357754),
    'Alpha_C2_D8': (0.0032206758,0.0419117495,33548.186848,0.85837308,1.149548310,0.049922927),
}

def rational_roots(expr, x, lo=0., hi=math.inf):
    """Isolate real roots of the exact rational numerator, then approximate."""
    p = sp.Poly(sp.cancel(expr).as_numer_denom()[0], x, domain=sp.QQ)
    if p.is_zero:
        raise ValueError('Identically zero stationary equation')
    out = []
    for (a,b), multiplicity in p.intervals(eps=sp.Rational(1,10**25)):
        v = float((a+b)/2)
        if lo < v < hi:
            out.append(v)
    return sorted(out)

class Shape:
    def __init__(self, name, order=None, delta=None):
        self.name, self.order, self.delta = name, order, delta
        self.alpha = order is not None
        if self.alpha:
            self.a = (1+delta)**(-1/6)
            t = sp.Symbol('t')
            s = (t**-2-1)/delta
            u = sp.Symbol('u')
            # derivative S'(u)=u^n(1-u)^n/B(n+1,n+1)
            n = order
            # exact factorial normalization avoids floating or symbolic beta remnants
            S = sp.integrate(u**n*(1-u)**n,u)*sp.factorial(2*n+1)/sp.factorial(n)**2
            A = sp.cancel(1+(t-1)*S.subs(u,s))
            Ap = sp.diff(A,t); App = sp.diff(Ap,t)
            B = sp.cancel(3*t*Ap-A)
            D = sp.cancel(3*t*sp.diff(B,t)-2*B)
            Q = sp.cancel((D**2+4*B**2+4*A**2)/t**2)
            R = 3*Ap; N = -sp.Rational(9,2)*t*App
            def roots(e):
                return [v**(1/3) for v in rational_roots(e,t,self.a**3,1.)]
            self.cstat = roots(B)
            self.kstat = roots(sp.diff(Q,t))
            self.joins = [self.a,1.]
            self.energy_edges = sorted(set(self.joins + sum([roots(e) for e in (R,N,2*R-N,N-R)],[])))
            self.center_Q = 24.
            self.zc = max([0.,*self.joins,*self.cstat],key=lambda z:self.eval(z)[0])
            self.Lc = self.eval(self.zc)[0]
        else:
            z = sp.Symbol('z', positive=True)
            g = 1/(1+z**3) if name=='Hayward' else (1+z**2)**(-sp.Rational(3,2))
            gp = sp.diff(g,z); gpp=sp.diff(gp,z)
            Q = sp.cancel((2*g+4*z*gp+z*z*gpp)**2+4*(2*g+z*gp)**2+4*g*g)
            self.kstat = rational_roots(sp.diff(Q,z),z)
            self.zc = 2**(1/3) if name=='Hayward' else math.sqrt(2)
            self.Lc = self.eval(self.zc)[0]
            self.cstat = [self.zc]; self.joins=[]; self.center_Q=24.
            self.energy_edges = ([0.5**(1/3),2**(1/3)] if name=='Hayward' else [math.sqrt(2/3),2.])
        self.global_candidates = [0.,*self.joins,*self.kstat]
        self.zK = max(self.global_candidates,key=lambda z:self.eval(z)[2])
        self.Qmax = self.eval(self.zK)[2]

    def eval(self,z):
        """Return C, C', Q=L^6*Khat, R=L^3*rhohat, N=L^3*(rhohat+pth at)."""
        if self.alpha:
            if z <= self.a:
                return z*z,2*z,24.,3.,0.
            if z >= 1.:
                return 1/z,-1/z**2,12/z**6,0.,0.
            t=z**3; s=min(1.,max(0.,(t**-2-1)/self.delta)); n=self.order
            # stable complementary beta evaluations, not expanded high degree polynomials
            chi=betainc(n+1,n+1,s); one=betainc(n+1,n+1,1-s)
            ds=-2/(self.delta*t**3); dds=6/(self.delta*t**4)
            S1=(s*(1-s))**n/beta(n+1,n+1)
            S2=n*(s*(1-s))**(n-1)*(1-2*s)/beta(n+1,n+1)
            ch1=S1*ds; ch2=S2*ds*ds+S1*dds
            A=one+chi*t; Ap=chi+(t-1)*ch1; App=2*ch1+(t-1)*ch2
            B=3*t*Ap-A; D=9*t*t*App+2*A
            # D = 3t B' - 2B = 9t² A'' + 2A (exact)
            return A/z,B/z**2,(D*D+4*B*B+4*A*A)/t**2,3*Ap,-4.5*t*App
        if self.name=='Hayward':
            u=1+z**3; g=1/u; gp=-3*z*z/u**2; gpp=-6*z/u**2+18*z**4/u**3
            R=3/u**2; N=9*z**3/u**3
        else:
            u=1+z*z; g=u**-1.5; gp=-3*z*u**-2.5; gpp=-3*u**-2.5+15*z*z*u**-3.5
            R=3*u**-2.5; N=7.5*z*z*u**-3.5
        return z*z*g,2*z*g+z*z*gp,(2*g+4*z*gp+z*z*gpp)**2+4*(2*g+z*gp)**2+4*g*g,R,N

    def scale(self,eps,mode):
        if self.alpha:
            return self.Lc*(1+eps)**(-1/3),eps
        if mode=='equal_depth':
            e=-math.expm1(-math.log1p(eps)*(0.5 if self.name=='Hayward' else 1/3))
        else:
            e=eps
        return self.Lc*(1-e)**(2/3 if self.name=='Hayward' else 1),e

    def signs(self,z):
        _,_,_,R,N=self.eval(z)
        return dict(NEC=N>=0, WEC=N>=0 and R>=0,
                    DEC=N>=0 and R>=0 and 2*R-N>=0, SEC=N>=0 and N-R>=0)

    def violations(self,L,lo,hi):
        """Exact-sign interval partition; endpoints have zero radial measure."""
        cuts=[lo]+[L*z for z in self.energy_edges if lo<L*z<hi]+[hi]
        bad=dict.fromkeys(CONDITIONS,0.)
        for a,b in zip(cuts,cuts[1:]):
            for key,ok in self.signs((a+b)/(2*L)).items():
                if not ok: bad[key]+=b-a
        return bad

    def window(self,L,lo,hi):
        candidates=[lo/L,hi/L]+[z for z in self.global_candidates if lo/L<z<hi/L]
        bad=self.violations(L,lo,hi)
        return dict(K_max=max(self.eval(z)[2] for z in candidates)/L**6,
                    **{f'{c}_fraction':1-bad[c]/(hi-lo) for c in CONDITIONS},
                    **{f'{c}_violating_length':bad[c] for c in CONDITIONS})

    def row(self,eps,mode):
        L,e=self.scale(eps,mode)
        f=lambda z: 1-self.eval(z)[0]/L
        # Split at all stationary points and joins; outside the final bracket f>0.
        end=max(4.,2/L+2)
        cuts=sorted(set([0.,*self.joins,*self.cstat,end]))
        roots=[]
        for a,b in zip(cuts,cuts[1:]):
            if f(a)==0: roots.append(a)
            if f(a)*f(b)<0: roots.append(brentq(f,a,b,xtol=1e-14,rtol=1e-14))
        if f(cuts[-1])==0: roots.append(cuts[-1])
        if len(roots)!=2: raise RuntimeError(f'{self.name}: {len(roots)} horizons at {eps}')
        zm,zp=roots; km=-self.eval(zm)[1]/L**2; kp=-self.eval(zp)[1]/L**2
        width=L*(zp-zm); d=self.Lc/L-1
        row=dict(model=self.name,mode=mode,epsilon_alpha=eps,epsilon_model=e,scale=L,
                 f_min=-d,y_min=L*self.zc,y_minus=L*zm,y_plus=L*zp,width=width,
                 kappa_minus=abs(km),kappa_plus=abs(kp),signed_slope_minus=km,signed_slope_plus=kp,
                 K_max=self.Qmax/L**6,y_K_max=L*self.zK,K_center=self.center_Q/L**6,
                 root_residual=max(abs(f(zm)),abs(f(zp))),
                 asymptotic_product=width*(abs(km)+abs(kp))/(8*d),
                 exterior_exact_from=L if self.alpha else '',
                 exterior_dev_sup_y_ge_1p5=0. if self.alpha and L<=1.5 else (1/1.5-self.eval(1.5/L)[0]/L),
                 Kmax_over_Kalpha=self.Qmax/12 if self.alpha else '',
                 NEC_global=not self.alpha,WEC_global=not self.alpha,
                 NEC_violating_length_global=self.violations(L,self.a*L,L)['NEC'] if self.alpha else 0.,
                 WEC_violating_length_global=self.violations(L,self.a*L,L)['WEC'] if self.alpha else 0.)
        for lo,hi,tag in ((0.,1.5,'window_0_1p5'),(0.,2.,'window_0_2')):
            row.update({tag+'_'+k:v for k,v in self.window(L,lo,hi).items()})
        if self.alpha:
            row.update({ 'transition_'+k:v for k,v in self.window(L,self.a*L,L).items()})
            row['transition_lo']=self.a*L; row['transition_hi']=L
        return row

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def load_reference_grid(path):
    """Use the actual Step 15 grid; reject incomplete or mismatched coverage."""
    with path.open(newline='', encoding='utf-8-sig') as f:
        refs = list(csv.DictReader(f))
    mapping = {}
    grids = {name: {} for name in REF}
    for r in refs:
        delta = float(r['Delta'])
        e = float(r['epsilon'])
        if not math.isfinite(delta) or not delta.is_integer() or delta <= 0:
            raise ValueError(f'Invalid reference Delta: {delta}')
        if not math.isfinite(e) or e <= 0:
            raise ValueError(f'Invalid reference epsilon: {e}')
        name = f"Alpha_{r['profile']}_D{int(delta)}"
        key = (name, round(math.log10(e), 10))
        if key in mapping:
            raise ValueError(f'Duplicate reference key {key}')
        mapping[key] = r
        if name in grids:
            grids[name][key[1]] = e
    base = grids['Alpha_C2_D1']
    if len(base) != 13:
        raise ValueError(f'Expected 13 reference epsilon values, found {len(base)}')
    for name, grid in grids.items():
        if grid.keys() != base.keys():
            raise ValueError(f'Reference grid mismatch for {name}: missing={sorted(base.keys()-grid.keys())}, extra={sorted(grid.keys()-base.keys())}')
        for key in base:
            if not math.isclose(grid[key], base[key], rel_tol=1e-10, abs_tol=0):
                raise ValueError(f'Reference epsilon mismatch for {name}/{key}')
    eps = np.array(sorted(base.values()), dtype=float)
    if not (math.isclose(eps[0], 1e-6, rel_tol=1e-12) and
            math.isclose(eps[-1], 1e-2, rel_tol=1e-12) and
            sum(math.isclose(e, BENCH, rel_tol=1e-12) for e in eps) == 1):
        raise ValueError('Reference grid must span 1e-6 to 1e-2 and contain 1e-4')
    return eps, mapping

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--reference',type=Path,default=None)
    parser.add_argument('--plots',action='store_true')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    prefix=args.output/'paso16_comparador_definitivo_'
    eps_values, mapping = (load_reference_grid(args.reference) if args.reference is not None else (DEFAULT_EPS, None))
    print('Epsilon grid source:', str(args.reference) if args.reference else 'default (no CSV regression)', flush=True)
    print('Epsilon grid:', ', '.join(f'{e:.15g}' for e in eps_values), flush=True)
    checks=[]
    def check(name,ok,detail=''):
        checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
    def close(name,a,b,rtol=2e-7,atol=1e-10):
        check(name,math.isclose(float(a),float(b),rel_tol=rtol,abs_tol=atol),f'{a:.15g} vs {b:.15g}')
    print('Alpha V2 / Step 16 | static comparison',flush=True)
    print(f'Python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__} sympy {sp.__version__}',flush=True)
    shapes=[]
    for n,d in [(2,1),(2,2),(2,4),(3,4),(2,8)]:
        s=Shape(f'Alpha_C{n}_D{d}',n,d); shapes.append(s)
        print('Isolated stationary points:',s.name,len(s.cstat),len(s.kstat),flush=True)
    shapes.extend([Shape('Hayward'),Shape('Bardeen')]); byname={s.name:s for s in shapes}
    # Independent dense-grid diagnostic for analytic extrema (not an interval certificate).
    for s in shapes:
        zs=np.linspace(0,1 if s.alpha else 12,40001)
        cv,qv=zip(*[(s.eval(z)[0],s.eval(z)[2]) for z in zs])
        check(s.name+'/global_C_grid',max(cv)<=s.Lc*(1+1e-10) and abs(max(cv)/s.Lc-1)<2e-6)
        check(s.name+'/global_Q_grid',max(qv)<=s.Qmax*(1+1e-10) and abs(max(qv)/s.Qmax-1)<2e-6)
        # independent derivative stencils away from joins and center
        for z in ([s.a+(1-s.a)*p for p in (.2,.5,.8)] if s.alpha else [.2,.8,2.]):
            h=1e-4; C=lambda x:s.eval(x)[0]
            d1=(C(z-2*h)-8*C(z-h)+8*C(z+h)-C(z+2*h))/(12*h)
            d2=(-C(z+2*h)+16*C(z+h)-30*C(z)+16*C(z-h)-C(z-2*h))/(12*h*h)
            q=d2*d2+4*(d1/z)**2+4*(C(z)/z**2)**2
            close(f'{s.name}/stencil_Cp/{z:.5f}',s.eval(z)[1],d1,2e-6,1e-7)
            close(f'{s.name}/stencil_Q/{z:.5f}',s.eval(z)[2],q,2e-5,1e-5)
    close('Hayward critical scale',byname['Hayward'].Lc,(4/27)**(1/3))
    close('Bardeen critical scale',byname['Bardeen'].Lc,2/(3*math.sqrt(3)))
    rows=[]; pairs=[]; windows=[]; fits=[]
    for mode in MODES:
        for eps in eps_values:
            current={s.name:s.row(float(eps),mode) for s in shapes}; rows.extend(current.values())
            expected=-math.expm1(math.log1p(float(eps))/3)
            for s in shapes:
                r=current[s.name]; key=f'{mode}/{eps:.3g}/{s.name}'
                check(key+'/horizons',0<r['y_minus']<r['y_min']<r['y_plus'] and r['root_residual']<1e-12 and r['signed_slope_minus']<0<r['signed_slope_plus'])
                check(key+'/finite_curvature',0<r['K_center']<=r['K_max']*(1+1e-12))
                if s.alpha or mode=='equal_depth': close(key+'/minimum_depth',r['f_min'],expected,1e-8,1e-14)
                else:
                    depth=-math.expm1(-(2/3 if s.name=='Hayward' else 1)*math.log1p(-float(eps)))
                    close(key+'/minimum_depth',r['f_min'],depth,1e-8,1e-14)
                if s.alpha:
                    check(key+'/exterior',r['scale']<1.5 and all(abs((1-s.eval(y/r['scale'])[0]/r['scale'])-(1-1/y))<1e-14 for y in (r['scale'],1.5,2.,10.)))
                    check(key+'/NEC_obstruction',r['NEC_violating_length_global']>0 and r['WEC_violating_length_global']>0)
                else:
                    check(key+'/NEC_WEC',all(s.signs(z)['WEC'] for z in [0.,.1,1.,10.,100.]))
            for s in shapes[:5]:
                a=current[s.name]; lo=a['transition_lo']; hi=a['transition_hi']
                for other in shapes[5:]:
                    b=current[other.name]; aw=s.window(a['scale'],lo,hi); bw=other.window(b['scale'],lo,hi)
                    p=dict(mode=mode,epsilon_alpha=eps,alpha=s.name,comparator=other.name,
                           width_ratio=a['width']/b['width'],kappa_minus_ratio=a['kappa_minus']/b['kappa_minus'],
                           kappa_plus_ratio=a['kappa_plus']/b['kappa_plus'],global_K_ratio=a['K_max']/b['K_max'],
                           common_transition_K_ratio=aw['K_max']/bw['K_max'],
                           depth_ratio=a['f_min']/b['f_min'],
                           WEC_violating_length_difference=a['WEC_violating_length_global']-b['WEC_violating_length_global'])
                    pairs.append(p)
                    for m,w in ((s,aw),(other,bw)):
                        windows.append(dict(mode=mode,epsilon_alpha=eps,alpha_window=s.name,comparator=other.name,model=m.name,lo=lo,hi=hi,**w))
    bench=[r for r in rows if math.isclose(r['epsilon_alpha'],BENCH,rel_tol=1e-12)]
    for name,values in REF.items():
        r=next(r for r in bench if r['model']==name and r['mode']==MODES[0])
        for key,value in zip(('width','kappa_minus','K_max','transition_WEC_fraction','scale','WEC_violating_length_global'),values):
            close('Step15 published/'+name+'/'+key,r[key],value,2e-7,1e-9)
    if mapping is not None:
        for r in rows:
            if not r['model'].startswith('Alpha') or r['mode']!=MODES[0]: continue
            key=(r['model'],round(math.log10(r['epsilon_alpha']),10)); old=mapping.get(key)
            check('Step15 CSV/'+str(key)+'/coverage',old is not None)
            if old:
                for new,prev in [('width','width'),('kappa_minus','kappa_minus'),('K_max','K_max'),('transition_WEC_fraction','WEC_fraction'),('scale','L_over_rs')]:
                    close('Step15 CSV/'+str(key)+'/'+new,r[new],float(old[prev]),2e-7,1e-10)
    for mode in MODES:
        for s in shapes:
            subset=[r for r in rows if r['mode']==mode and r['model']==s.name and r['epsilon_alpha']<=1e-3*(1+1e-12)]
            for field,target in [('width',.5),('kappa_minus',.5),('kappa_plus',.5),('f_min',1.)]:
                x=np.log([r['epsilon_alpha'] for r in subset]); y=np.log([abs(r[field]) for r in subset]); p,b=np.polyfit(x,y,1)
                r2=1-np.sum((y-p*x-b)**2)/np.sum((y-y.mean())**2)
                fits.append(dict(mode=mode,model=s.name,metric=field,exponent=p,R2=r2,expected=target,epsilon_min=min(r['epsilon_alpha'] for r in subset),epsilon_max=max(r['epsilon_alpha'] for r in subset)))
                check(f'{mode}/{s.name}/fit/{field}',abs(p-target)<.025 and r2>.999, f'p={p:.9f} R2={r2:.9f}')
    check('coverage',len(rows)==182 and len(pairs)==260 and len(windows)==520 and len(fits)==56)
    for suffix,data in [('resultados',rows),('benchmark',bench),('ratios',pairs),('ventanas',windows),('ajustes',fits),('checks',checks)]:
        write_csv(Path(str(prefix)+suffix+'.csv'),data)
    failures=[c for c in checks if c['status']!='PASS']
    summary=dict(status='FAIL' if failures else 'PASS',checks=len(checks),failed=len(failures),rows=len(rows),unique_geometries=117,reference_csv=str(args.reference) if args.reference else None,epsilon_grid=eps_values.tolist(),
                 note='Alpha geometries repeated in both protocols; finite-grid regression and static diagnostics only.',versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sympy=sp.__version__))
    Path(str(prefix)+'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for mode in MODES:
        print('\n',mode,' epsilon_alpha=1e-4',flush=True)
        print(f'{"model":18} {"width":>12} {"kappa-":>12} {"Kglobal":>12} {"WEC bad len":>12}')
        for r in bench:
            if r['mode']==mode: print(f"{r['model']:18} {r['width']:12.6g} {r['kappa_minus']:12.6g} {r['K_max']:12.6g} {r['WEC_violating_length_global']:12.6g}")
    if args.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for mode in MODES:
            for field,label in [('width','Trapped coordinate width / rs'),('kappa_minus','Inner surface gravity / Schwarzschild'),('K_max','Global Kretschmann times rs^4')]:
                fig,ax=plt.subplots(figsize=(9,5.5))
                for s in shapes:
                    group=[r for r in rows if r['mode']==mode and r['model']==s.name]
                    ax.loglog([r['epsilon_alpha'] for r in group],[r[field] for r in group],label=s.name)
                ax.set(xlabel='Alpha relative critical distance',ylabel=label,title=mode); ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
                fig.savefig(str(prefix)+mode+'_'+field+'.png',dpi=160); plt.close(fig)
    print('\n',json.dumps(summary,indent=2),flush=True)
    for c in failures: print('FAIL:',c,flush=True)
    return 1 if failures else 0

if __name__=='__main__':
    raise SystemExit(main())
