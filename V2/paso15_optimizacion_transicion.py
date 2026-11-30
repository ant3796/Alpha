"""Alpha V2 Step 15. Finite-grid Pareto optimization, xi=1.
Exact rational isolation of stationary roots, numerical objective values.
Full-transition WEC is a radial length fraction, not a volume fraction.
No previous files are modified. Requires numpy, scipy, sympy, matplotlib.
"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import sympy as sy
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
PREFIX='paso15_optimizacion_transicion'
EPS=(1e-6,2e-6,5e-6,1e-5,2e-5,5e-5,1e-4,2e-4,5e-4,1e-3,2e-3,5e-3,1e-2)
BENCH=1e-4
DELTAS=(1,2,4,8)
PROFILES={2:(0,0,0,10,-15,6),3:(0,0,0,0,35,-84,70,-20),4:(0,0,0,0,0,126,-420,540,-315,70)}
T=sy.symbols('t')
N=20000

def save(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def isolate(expr,d):
    """t=z^3; isolate all interior roots over QQ, exclude exact endpoints."""
    num,den=sy.fraction(sy.cancel(expr))
    p=sy.Poly(num,T,domain=sy.QQ)
    if p.is_zero or len(sy.Poly(den,T).terms())!=1: raise ValueError('Invalid polynomial')
    # Remove exact boundary roots before isolation, including algebraic joins.
    for factor in (sy.Poly(T-1,T,domain=sy.QQ),sy.Poly(sy.minimal_polynomial(1/sy.sqrt(1+d),T),T,domain=sy.QQ)):
        while p.degree()>=factor.degree() and p.rem(factor).is_zero:
            p=p.exquo(factor)
    roots=[]
    for (a,b),m in p.intervals(eps=sy.Rational(1,10**24)):
        if b<=0 or a>=1 or (b>0 and (1+d)*b*b<=1): continue
        if not (a>0 and (1+d)*a*a>1 and b<1): raise ValueError('Ambiguous boundary root')
        roots.append((a,b,int(m)))
    return roots

def mid(iv): return (iv[0]+iv[1])/2

def zof(t): return float(t.evalf(55)**sy.Rational(1,3))

class Shape:
    def __init__(self,n,d):
        self.n,self.d=n,d; self.zi=(1+d)**(-1/6); self.name=f'C{n}'
        s=sy.symbols('s'); chi=sum(v*s**i for i,v in enumerate(PROFILES[n]))
        self.join_ok=chi.subs(s,0)==0 and chi.subs(s,1)==1 and all(sy.diff(chi,s,j).subs(s,b)==0 for j in range(1,n+1) for b in (0,1))
        # C=B/z, C'=D/z^2, C''=E/z^3; t=z^3.
        B=sy.expand(1+chi.subs(s,(T**-2-1)/d)*(T-1))
        D=sy.expand(3*T*sy.diff(B,T)-B)
        E=sy.expand(3*T*sy.diff(D,T)-2*D)
        Q=sy.expand((E**2+4*D**2+4*B**2)/T**2)
        self.candidates=[]
        for kind,eq,val in [('C',D,B),('Q',sy.diff(Q,T),Q)]:
            for iv in isolate(eq,d):
                t=mid(iv); z=zof(t); v=val.subs(T,t).evalf(55)
                if kind=='C': v/=t.evalf(55)**sy.Rational(1,3)
                self.candidates.append(dict(profile=self.name,Delta=d,quantity=kind,kind='stationary',z=z,value=float(v),multiplicity=iv[2],t_lower=str(iv[0]),t_upper=str(iv[1])))
            for z,v in [(self.zi,self.zi**2 if kind=='C' else 24.),(1.,1. if kind=='C' else 12.)]:
                self.candidates.append(dict(profile=self.name,Delta=d,quantity=kind,kind='join',z=z,value=v,multiplicity=0,t_lower='',t_upper=''))
        self.cm=max((r for r in self.candidates if r['quantity']=='C'),key=lambda r:r['value'])
        self.qm=max((r for r in self.candidates if r['quantity']=='Q'),key=lambda r:r['value'])
        self.Lc=self.cm['value']; self.kc=16*np.pi/np.sqrt(3)/self.Lc**3
        # Signs of rho, rho+pt, rho-pt, pt, respectively (positive factors omitted).
        eqs=[B+D,2*B-E,2*B+4*D+E,-2*D-E]
        ivs=sorted([iv for e in eqs for iv in isolate(e,d)],key=mid)
        merged=[]
        for a,b,m in ivs:
            if merged and a<=merged[-1][1]:
                aa,bb,_=merged[-1]; merged[-1]=(min(a,aa),max(b,bb),1)
            else: merged.append((a,b,m))
        t0=1/sy.sqrt(1+d); edges=[t0]+[mid(iv) for iv in merged]+[sy.Integer(1)]
        self.segments=[]
        for i,(a,b) in enumerate(zip(edges,edges[1:])):
            left=merged[i-1][1] if i else t0; right=merged[i][0] if i<len(merged) else sy.Integer(1)
            m=sy.Rational(str(((left+right)/2).evalf(55)))
            if not left<m<right: raise ValueError('Invalid sign interval')
            rho,nec,other,pt=[bool(e.subs(T,m)>=0) for e in eqs]
            self.segments.append(dict(profile=self.name,Delta=d,z_left=zof(a),z_right=zof(b),NEC=nec,WEC=rho and nec,DEC=rho and nec and other,SEC=nec and pt))
        self.frac={key:sum(r['z_right']-r['z_left'] for r in self.segments if r[key])/(1-self.zi) for key in ('NEC','WEC','DEC','SEC')}
        zz=np.linspace(self.zi,1,12)[1:-1]
        exact=np.array([[float(e.subs(T,sy.Rational(str(z))**3).evalf(55))/z**j for z in zz] for j,e in enumerate((B,D,E),1)])
        self.err=float(np.max(abs(np.array(self.transition(zz))-exact)/np.maximum(1,abs(exact))))
    def transition(self,z):
        z=np.asarray(z,dtype=float); s=np.clip((z**-6-1)/self.d,0,1)
        p=np.polynomial.polynomial.polyval(np.minimum(s,1-s),PROFILES[self.n]); chi=np.where(s<=.5,p,1-p)
        n=self.n; A=math.factorial(2*n+1)/math.factorial(n)**2
        sp=-6*z**-7/self.d; spp=42*z**-8/self.d
        chis=A*s**n*(1-s)**n; chiss=A*n*s**(n-1)*(1-s)**(n-1)*(1-2*s)
        cp=chis*sp; cpp=chiss*sp**2+chis*spp
        g=z*z-1/z; gp=2*z+1/z**2; gpp=2-2/z**3
        return 1/z+chi*g,-1/z**2+cp*g+chi*gp,2/z**3+cpp*g+2*cp*gp+chi*gpp
    def shape(self,z):
        z=np.asarray(z,dtype=float); c,cp,cpp=[np.empty_like(z) for _ in range(3)]
        core=z<=self.zi; ext=z>=1; m=~(core|ext)
        c[core],cp[core],cpp[core]=z[core]**2,2*z[core],2
        t=z[ext]; c[ext],cp[ext],cpp[ext]=1/t,-1/t**2,2/t**3
        c[m],cp[m],cpp[m]=self.transition(z[m]); return c,cp,cpp
    def case(self,eps):
        L=self.Lc*(1+eps)**(-1/3); k=self.kc*(1+eps)
        f=lambda z:float(1-self.shape(z)[0]/L)
        pts=sorted(set([0.,self.zi,1.,max(2.,2/L)]+[r['z'] for r in self.candidates if r['quantity']=='C']))
        roots=[]
        for a,b in zip(pts,pts[1:]):
            fa,fb=f(a),f(b)
            if fa==0: roots.append(a)
            if fa*fb<0: roots.append(brentq(f,a,b,xtol=1e-14))
        if len(roots)!=2: raise RuntimeError(f'{self.name}, {self.d}, {eps}: {len(roots)} horizons')
        zm,zp=roots; ym,yp=L*zm,L*zp
        sm=-float(self.shape(zm)[1])/L**2; sp=-float(self.shape(zp)[1])/L**2
        ext=np.linspace(L,5*max(1.,L),N)
        dev=float(np.max(abs((1-self.shape(ext/L)[0]/L)-(1-1/ext))))
        # Legacy trimmed window, only for regression against Step 14.
        zz=np.linspace(self.zi+3e-4/L,1-3e-4/L,N); c,cp,cpp=self.transition(zz)
        rho=(c/zz**2+cp/zz)/L**3; pt=-(cp/zz+cpp/2)/L**3
        wec=float(np.mean((rho>=0)&(rho+pt>=0)))
        zgrid=np.linspace(self.zi,1,N); c,cp,cpp=self.transition(zgrid)
        Kgrid=(cpp**2+4*(cp/zgrid)**2+4*(c/zgrid**2)**2)/L**6
        K=self.qm['value']/L**6
        return dict(profile=self.name,Delta=self.d,xi=1.,epsilon=eps,kcrit=self.kc,k=k,L_over_rs=L,y_inner=L*self.zi,ycrit=self.Lc*self.cm['z'],f_min=f(self.cm['z']),y_minus=ym,y_plus=yp,width=yp-ym,kappa_minus=abs(sm),kappa_plus=abs(sp),K_max=K,y_K_max=L*self.qm['z'],K_grid_max=float(np.max(Kgrid)),K_core=24/L**6,K_trigger=12/L**6,K_over_trigger=self.qm['value']/12,NEC_fraction=self.frac['NEC'],WEC_fraction=self.frac['WEC'],DEC_fraction=self.frac['DEC'],SEC_fraction=self.frac['SEC'],WEC_trimmed_sampled=wec,exterior_deviation=dev,root_residual=max(abs(f(zm)),abs(f(zp))),slope_minus=sm,slope_plus=sp)

def pareto(rows):
    v=np.array([[r['width'],r['kappa_minus'],r['K_max'],-r['WEC_fraction']] for r in rows])
    for i,r in enumerate(rows):
        mask=np.all(v<=v[i],axis=1)&np.any(v<v[i],axis=1)
        r['pareto']=not bool(np.any(mask)); r['dominated_by']=';'.join(f"{rows[j]['profile']}/D={rows[j]['Delta']}" for j in np.flatnonzero(mask))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',type=Path,default=HERE/'paso14_auditoria_curvatura_resultados.csv')
    ap.add_argument('--output-dir',type=Path,default=HERE); ap.add_argument('--plots',action='store_true')
    args=ap.parse_args(); out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    with args.reference.open(encoding='utf-8-sig',newline='') as f: refrows=list(csv.DictReader(f))
    refs={float(r['epsilon']):r for r in refrows}
    if len(refrows)!=13 or set(refs)!=set(EPS): raise ValueError('Invalid Step 14 reference')
    rows=[]; checks=[]; candidates=[]; segments=[]
    def check(label,ok): checks.append(dict(check=label,status='PASS' if bool(ok) else 'FAIL'))
    print('ALPHA V2 | STEP 15 | MULTIOBJECTIVE TRANSITION OPTIMIZATION',flush=True)
    print('3 profiles x 4 Delta x 13 epsilon; WEC = full radial length fraction; no scalar score.',flush=True)
    for n in PROFILES:
        for d in DELTAS:
            s=Shape(n,d); key=f'C{n}/D={d}'; candidates.extend(s.candidates); segments.extend(s.segments)
            check(key+': exact endpoint smoothness',s.join_ok)
            check(key+': symbolic derivative agreement',s.err<1e-10)
            check(key+': interior compactness maximum',s.cm['kind']=='stationary' and s.Lc>1)
            check(key+': curvature maximum above core/exterior',s.qm['kind']=='stationary' and s.qm['value']>24)
            check(key+': energy partition',all(-1e-12<=v<=1+1e-12 for v in s.frac.values()) and abs(sum(r['z_right']-r['z_left'] for r in s.segments)-(1-s.zi))<1e-12)
            rr=[s.case(e) for e in EPS]; rows.extend(rr)
            check(key+': horizon pairs and slopes',all(r['root_residual']<1e-11 and r['slope_minus']<0<r['slope_plus'] and r['width']>0 for r in rr))
            check(key+': equal minimum depth',all(abs(r['f_min']-(1-(1+r['epsilon'])**(1/3)))<1e-12 for r in rr))
            check(key+': maximum vs dense grid',all(r['K_max']*(1-1e-5)<=r['K_grid_max']<=r['K_max']*(1+1e-10) for r in rr))
            check(key+': sampled exact exterior',all(r['exterior_deviation']<1e-13 for r in rr))
            check(key+': finite curvature and scaling',all(np.isfinite(r['K_max']) and abs(r['K_core']/r['K_trigger']-2)<1e-12 and abs(r['K_max']/r['K_trigger']-r['K_over_trigger'])<1e-8 for r in rr))
            b=next(r for r in rr if r['epsilon']==BENCH)
            print(f"{key:8s} kc={s.kc:.10f} width={b['width']:.8e} k-={b['kappa_minus']:.8e} K={b['K_max']:.6f} WEC={b['WEC_fraction']:.8f}",flush=True)
            if n==2 and d==1:
                for field,rf,tol in [('k','k',1e-9),('L_over_rs','L_over_rs',1e-10),('y_minus','y_minus',5e-9),('y_plus','y_plus',5e-9),('kappa_minus','kappa_minus',5e-8),('kappa_plus','kappa_plus',5e-8),('K_max','K_analytic_max',1e-4),('y_K_max','y_analytic_max',1e-8),('WEC_trimmed_sampled','WEC_fraction',1e-4)]:
                    check('Step 14 all 13: '+field,all(abs(r[field]-float(refs[r['epsilon']][rf]))<=tol for r in rr))
    for e in EPS: pareto([r for r in rows if r['epsilon']==e])
    bench=[r.copy() for r in rows if r['epsilon']==BENCH]; base=bench[0]
    for r in bench:
        r.update(width_ratio_base=r['width']/base['width'],kappa_ratio_base=r['kappa_minus']/base['kappa_minus'],K_ratio_base=r['K_max']/base['K_max'],WEC_change_pp=100*(r['WEC_fraction']-base['WEC_fraction']))
    check('complete grid',len(rows)==156)
    check('nonempty Pareto front at each epsilon',all(any(r['pareto'] for r in rows if r['epsilon']==e) for e in EPS))
    print('\nPARETO FRONT epsilon=1e-4')
    for r in bench: print(f"{'FRONT' if r['pareto'] else 'DOMINATED':10s} {r['profile']} Delta={r['Delta']} width/base={r['width_ratio_base']:.6f} k-/base={r['kappa_ratio_base']:.6f} K/base={r['K_ratio_base']:.6f} WEC change={r['WEC_change_pp']:+.4f} pp")
    for r in checks: print(r['status'],'|',r['check'])
    count=sum(r['status']=='PASS' for r in checks); print(f'RESULT: {count}/{len(checks)} '+('PASS' if count==len(checks) else 'FAIL'))
    for suffix,data in [('resultados',rows),('benchmark',bench),('pareto',[r for r in bench if r['pareto']]),('estacionarios',candidates),('energia',segments),('checks',checks)]:
        path=out/f'{PREFIX}_{suffix}.csv'; save(path,data); print(path)
    if args.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for n in PROFILES:
            rr=[r for r in bench if r['profile']==f'C{n}']
            for a,field,label in zip(ax.flat,('width','kappa_minus','K_max','WEC_fraction'),('Width / rs','Kappa minus / Schwarzschild','Global Khat maximum','Full transition WEC length fraction')):
                a.plot([r['Delta'] for r in rr],[r[field] for r in rr],'o-',label=f'C{n}')
                for r in rr:
                    if r['pareto']: a.scatter(r['Delta'],r[field],s=120,facecolors='none',edgecolors='black',linewidths=1,zorder=5)
                a.set(xlabel='Delta',ylabel=label,xticks=DELTAS); a.grid(alpha=.25)
        ax[0,0].legend(title='Black rings: Pareto front'); fig.suptitle('Alpha Step 15 | epsilon=1e-4, xi=1')
        fig.savefig(out/f'{PREFIX}.png',dpi=180); plt.close(fig)
    return 0 if count==len(checks) else 1

if __name__=='__main__': raise SystemExit(main())
