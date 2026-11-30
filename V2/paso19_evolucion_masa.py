#!/usr/bin/env python3
"""Alpha V2 Step 19. Static mass sequences; no dynamical evaporation law."""
import argparse,csv,hashlib,json,math,platform
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import brentq
import sympy as sp
G=6.67430e-11; c=299792458.; hb=6.62607015e-34/(2*math.pi); kb=1.380649e-23; MS=1.98847e30
P='paso19_evolucion_masa_'; P18='paso18_primera_ley_'
SHA18='935dd559b4dc4e73464c545a6b40d34ce6a31f66a97561e9419dcf1508f4df78'
ALPHA={'Alpha_C2_D1':(2,1),'Alpha_C2_D2':(2,2),'Alpha_C2_D4':(2,4),'Alpha_C3_D4':(3,4),'Alpha_C2_D8':(2,8)}
EPS=(1e-6,2e-6,5e-6,1e-5,2e-5,5e-5,1e-4,2e-4,5e-4,1e-3,2e-3,5e-3,1e-2)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
def rs(M): return 2*G*M/c**2
def Ts(M): return hb*c**3/(8*math.pi*G*M*kb)
def fd(fun,h): return (-fun(2*h)+8*fun(h)-8*fun(-h)+fun(-2*h))/(12*h)
class Shape:
    def __init__(self,name,n,D):
        self.name=name; self.n=n; self.D=D; self.a=(1+D)**(-1/6)
        t,s=sp.symbols('t s'); S=sp.integrate(s**n*(1-s)**n,s)*sp.factorial(2*n+1)/sp.factorial(n)**2
        A=sp.cancel(1+(t-1)*S.subs(s,(t**-2-1)/D)); B=sp.cancel(3*t*sp.diff(A,t)-A); D2=sp.cancel(3*t*sp.diff(B,t)-2*B)
        Q=sp.cancel((D2**2+4*B**2+4*A**2)/t**2)
        def roots(e,lo,hi):
            p=sp.Poly(sp.cancel(e).as_numer_denom()[0],t,domain=sp.QQ)
            return sorted(float((a+b)/2)**(1/3) for (a,b),m in p.intervals(eps=sp.Rational(1,10**24)) if lo<float((a+b)/2)<hi)
        stat=roots(B,self.a**3,1.)
        if len(stat)!=1: raise ValueError(f'{name}: unexpected compactness stationary roots {stat}')
        self.zc=stat[0]; self.Lc=self.eval(self.zc)[0]
        kstat=roots(sp.diff(Q,t),self.a**3,1.)
        self.Qmax=max(self.Q(z) for z in [0.,self.a,1.,*kstat])
        peaks=roots(2*A*D2-B**2,self.zc**3,1.)
        if len(peaks)!=1: raise ValueError(f'{name}: unexpected temperature stationary roots {peaks}')
        self.zpeak=peaks[0]; self.xpeak=(self.Lc/self.eval(self.zpeak)[0])**1.5; self.xjoin=self.Lc**1.5
    def eval(self,z):
        if z<=self.a: return z*z,2*z,2.
        if z>=1: return 1/z,-1/z**2,2/z**3
        s=(z**-6-1)/self.D; n=self.n
        chi=s**3*(10+s*(-15+6*s)) if n==2 else s**4*(35+s*(-84+s*(70-20*s)))
        norm=math.factorial(2*n+1)/math.factorial(n)**2
        ds=-6*z**-7/self.D; dds=42*z**-8/self.D
        sp1=norm*(s*(1-s))**n; sp2=norm*n*(s*(1-s))**(n-1)*(1-2*s)
        chp=sp1*ds; chpp=sp2*ds**2+sp1*dds
        A=z*z-1/z; Ap=2*z+1/z**2; App=2-2/z**3
        return 1/z+chi*A,-1/z**2+chi*Ap+chp*A,2/z**3+chi*App+2*chp*Ap+chpp*A
    def Q(self,z):
        if z<=self.a: return 24.
        C,Cp,Cpp=self.eval(z); return Cpp**2+4*(Cp/z)**2+4*(C/z**2)**2
    def horizons(self,L):
        f=lambda z:self.eval(z)[0]-L
        return brentq(f,0,self.zc,xtol=5e-15,rtol=1e-15),brentq(f,self.zc,max(2.,2/L),xtol=5e-15,rtol=1e-15)
    def fixed_tau(self,x):
        L=self.Lc*x**(-2/3); _,zp=self.horizons(L); return -self.eval(zp)[1]/L**2/x

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--reference',type=Path,default=Path(__file__).resolve().parent/(P18+'resultados.csv')); ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent); ap.add_argument('--K0',type=float,default=None,help='Trigger curvature in m^-4; default illustrative C2 D4 Mcrit=10 Msun'); ap.add_argument('--plots',action='store_true'); a=ap.parse_args()
    root=a.reference.parent; out=a.output
    s18={k:root/(P18+k+'.csv') for k in ('resultados','benchmark','checks','variacion_escala','integrabilidad')}; s18.update(summary=root/(P18+'summary.json'),script=root/'paso18_primera_ley.py'); s18['resultados']=a.reference
    h18={k:sha(v) for k,v in s18.items()}; rep=json.loads(s18['summary'].read_text(encoding='utf-8-sig'))
    if h18['script']!=SHA18 or rep['script_sha256']!=SHA18 or (rep['status'],rep['checks'],rep['failed'],rep['rows'])!=('PASS',21553,0,1980): raise ValueError('Step 18 provenance mismatch')
    ck=read(s18['checks']); r18=read(s18['resultados']); b18=read(s18['benchmark'])
    if len(ck)!=21553 or len({r['check'] for r in ck})!=21553 or any(r['status']!='PASS' for r in ck): raise ValueError('Step 18 checks mismatch')
    key=lambda r:(r['mode'],r['model'],float(r['epsilon_alpha']),float(r['mass_solar']),r['path'])
    idx18={key(r):r for r in r18}
    if len(idx18)!=1980 or len(r18)!=1980 or len(b18)!=39 or any(idx18.get(key(r))!=r for r in b18) or len(read(s18['variacion_escala']))!=182 or len(read(s18['integrabilidad']))!=14: raise ValueError('Step 18 coverage mismatch')
    previous={}
    for number,stem,manifest in [(16,'paso16_comparador_definitivo_',rep['step16_sha256']),(17,'paso17_termodinamica_estatica_',rep['step17_sha256'])]:
        files={k:root/(stem+k+('.json' if k=='summary' else '.csv')) for k in manifest if k!='script'}; files['script']=root/(stem[:-1]+'.py')
        actual={k:sha(v) for k,v in files.items()}
        if actual!=manifest: raise ValueError(f'Step {number} hashes mismatch')
        previous[str(number)]=actual
    geo=read(root/'paso16_comparador_definitivo_resultados.csv'); geoidx={(r['model'],float(r['epsilon_alpha'])):r for r in geo if r['mode']=='equal_depth'}
    checks=[]; rows=[]; critical=[]; fits=[]
    def check(name,ok,detail=''): checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
    def close(name,v,w,rtol=1e-9,atol=1e-12): check(name,math.isfinite(v) and math.isfinite(w) and math.isclose(v,w,rel_tol=rtol,abs_tol=atol),f'{v:.16g} vs {w:.16g}')
    shapes=[Shape(m,*nd) for m,nd in ALPHA.items()]; target=next(s for s in shapes if s.name=='Alpha_C2_D4')
    K0=a.K0 if a.K0 is not None else 12/(rs(10*MS)**4*target.Lc**6)
    if not math.isfinite(K0) or K0<=0: raise ValueError('K0 must be positive and finite')
    ellP=math.sqrt(hb*G/c**3); x0=math.sqrt(1+1e-4)
    for s in shapes:
        name=s.name; Mcrit=c**2/(2*G)*(12/K0)**.25/s.Lc**1.5; Tcrit=Ts(Mcrit); L0=s.Lc*x0**(-2/3)
        check(name+'/nondegenerate',s.eval(s.zc)[2]<0 and s.Lc>1)
        close(name+'/critical_slope',s.eval(s.zc)[1],0.,0.,1e-10)
        close(name+'/Kcrit',12/(s.Lc**6*rs(Mcrit)**4),K0,1e-12,0)
        C,Cp,Cpp=s.eval(s.zpeak); close(name+'/peak_stationary',2*C*Cpp-Cp**2,0.,0.,1e-9)
        check(name+'/peak_inside_transition',1<s.xpeak<s.xjoin and s.zc<s.zpeak<1)
        for eps in EPS:
            g=geoidx[(name,eps)]; L=s.Lc*(1+eps)**(-1/3); zm,zp=s.horizons(L); kp=-s.eval(zp)[1]/L**2; km=s.eval(zm)[1]/L**2; y=zp*L; tag=f'{name}/regression/{eps:g}'
            for k,v in [('scale',L),('y_minus',L*zm),('y_plus',y),('kappa_minus',km),('kappa_plus',kp),('K_max',s.Qmax/L**6)]: close(tag+'/'+k,v,float(g[k]),2e-8,1e-11)
            close(tag+'/Step18_fixed_K',(2/3)*y+(1/3)*kp*y*y,float(idx18[('equal_depth',name,eps,10.,'fixed_K_alpha')]['TdS_over_dE_ADM']),2e-8)
        xs=sorted(set([.1,.25,.5,.75,.9,.99,.999,1.,x0,s.xpeak,s.xjoin,*[1+float(v) for v in np.geomspace(1e-7,.1,121)],*[float(v) for v in np.geomspace(1.11,100,101)]]))
        for path in ('fixed_K_alpha','autosimilar'):
            for x in xs:
                M=Mcrit*x; R=rs(M); L=s.Lc*x**(-2/3) if path=='fixed_K_alpha' else L0; K=12/(L**6*R**4); depth=1-s.Lc/L
                row=dict(model=name,path=path,x=x,mass_kg=M,mass_solar=M/MS,lambda_ratio=L,f_min=depth,K_alpha_m4=K,K_max_m4=s.Qmax/12*K,K_center_m4=2*K,phase='',y_minus='',y_plus='',r_minus_m='',r_plus_m='',kappa_minus_ratio='',kappa_plus_ratio='',T_H_K='',T_over_Tsch_crit='',S_BH_over_kB='',heat_capacity_J_K='',heat_capacity_normalized='',dTnorm_dlnM='',thermal_ADM_fraction='',heat_capacity_status='not_applicable')
                tag=f'{name}/{path}/{x:.17g}'; close(tag+'/K_scaling',K,K0 if path=='fixed_K_alpha' else K0*(x0/x)**4,2e-12,0)
                if path=='fixed_K_alpha' and x<1:
                    row['phase']='horizonless'; check(tag+'/no_horizon',depth>0)
                elif path=='fixed_K_alpha' and x==1:
                    y=s.Lc*s.zc; row.update(phase='extremal',y_minus=y,y_plus=y,r_minus_m=y*R,r_plus_m=y*R,kappa_minus_ratio=0.,kappa_plus_ratio=0.,T_H_K=0.,T_over_Tsch_crit=0.,S_BH_over_kB=math.pi*(y*R)**2/ellP**2,heat_capacity_status='limit_only'); close(tag+'/extremal',depth,0.)
                else:
                    zm,zp=s.horizons(L); Cm,Cpm,_=s.eval(zm); Co,Cp,Cpp=s.eval(zp); km=Cpm/L**2; kp=-Cp/L**2; y=zp*L; tau=kp/x; p=1/3 if path=='fixed_K_alpha' else 1.
                    slope=tau*(1/3-(2/3)*L*Cpp/Cp**2) if p!=1 else -tau
                    row.update(phase='two_horizons',y_minus=zm*L,y_plus=y,r_minus_m=zm*L*R,r_plus_m=y*R,kappa_minus_ratio=km,kappa_plus_ratio=kp,T_H_K=tau*Tcrit,T_over_Tsch_crit=tau,S_BH_over_kB=math.pi*(y*R)**2/ellP**2,dTnorm_dlnM=slope,thermal_ADM_fraction=(1-p)*y+p*kp*y*y)
                    check(tag+'/ordered',0<zm<s.zc<zp and km>0 and kp>0); close(tag+'/root_inner',Cm,L); close(tag+'/root_outer',Co,L)
                    if path=='fixed_K_alpha' and x==s.xpeak:
                        row['heat_capacity_status']='pole'; close(tag+'/zero_derivative',slope,0.,0.,1e-8)
                    else:
                        Cnorm=x/slope; row.update(heat_capacity_normalized=Cnorm,heat_capacity_J_K=Cnorm*Mcrit*c*c/Tcrit,heat_capacity_status='positive' if Cnorm>0 else 'negative')
                        check(tag+'/capacity_sign',(Cnorm>0)==(path=='fixed_K_alpha' and x<s.xpeak))
                        if path=='fixed_K_alpha' and x!=s.xjoin:
                            h=min(1e-4,math.log(x)*.04,abs(math.log(x/s.xpeak))*.04,abs(math.log(x/s.xjoin))*.04)
                            if h>1e-9: close(tag+'/derivative_fd',fd(lambda q:s.fixed_tau(x*math.exp(q)),h),slope,2e-5,2e-6)
                        elif path=='autosimilar': close(tag+'/auto_T',tau*x,-s.eval(s.horizons(L0)[1])[1]/L0**2)
                    if path=='fixed_K_alpha' and x>=s.xjoin: close(tag+'/exact_Schw_T',kp,1.,1e-9); close(tag+'/exact_Schw_radius',y,1.,1e-9)
                rows.append(row)
        taupeak=s.fixed_tau(s.xpeak); Mplanck=c**2/(2*G)*(12*ellP**4)**.25/s.Lc**1.5
        dx=np.geomspace(1e-7,1e-4,25); vals=[]
        for d in dx:
            x=1+float(d); L=s.Lc*x**(-2/3); zm,zp=s.horizons(L); Co,Cp,Cpp=s.eval(zp); tau=-Cp/L**2/x; slope=tau*(1/3-(2/3)*L*Cpp/Cp**2); vals.append([tau,L*(zp-zm),x/slope])
        for j,metric in enumerate(('temperature','width_over_rs','heat_capacity_positive')):
            lx=np.log(dx); ly=np.log(np.array(vals)[:,j]); p,b=np.polyfit(lx,ly,1); R2=1-np.sum((ly-p*lx-b)**2)/np.sum((ly-ly.mean())**2)
            fits.append(dict(model=name,metric=metric,exponent=p,R2=R2,expected=.5)); check(name+'/fit/'+metric,abs(p-.5)<.015 and R2>.999)
        critical.append(dict(model=name,lambda_crit=s.Lc,y_crit=s.Lc*s.zc,K_alpha_m4=K0,Mcrit_kg=Mcrit,Mcrit_solar=Mcrit/MS,Mcrit_planck_trigger_kg=Mplanck,x_temperature_max=s.xpeak,M_at_Tmax_solar=Mcrit*s.xpeak/MS,Tmax_K=taupeak*Tcrit,Tmax_over_Tsch_Mcrit=taupeak,x_exact_Schw_exterior_horizon=s.xjoin,Kmax_over_Kalpha=s.Qmax/12))
    check('unique_rows',len({(r['model'],r['path'],r['x']) for r in rows})==len(rows)); check('unique_checks',len({r['check'] for r in checks})==len(checks)); check('coverage',len(critical)==5 and len(fits)==15)
    out.mkdir(parents=True,exist_ok=True)
    for suffix,data in [('resultados',rows),('criticos',critical),('ajustes',fits),('checks',checks)]: write(out/(P+suffix+'.csv'),data)
    failed=[r for r in checks if r['status']!='PASS']; report=dict(status='FAIL' if failed else 'PASS',checks=len(checks),failed=len(failed),rows=len(rows),critical_rows=len(critical),fits=len(fits),K0_m4=K0,K0_choice='user input' if a.K0 is not None else 'illustrative: Alpha_C2_D4 Mcrit=10 solar masses; not physical calibration',script_sha256=sha(Path(__file__)),step18_sha256=h18,previous_sha256=previous,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sympy=sp.__version__),assumptions=['Static families only; no time evolution, flux, backreaction, stability or remnant formation claim.','Area entropy conditional. Heat capacity is d(Mc^2)/dT along chosen path, not proof of stability.','K_alpha is trigger, not hard curvature bound.','Mcrit is a reference mass only on autosimilar path.','Extremal T=0 denotes limit; no horizon temperature assigned to horizonless states.'])
    if a.plots:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        report['versions']['matplotlib']=matplotlib.__version__
        for field,label,suffix in [('T_over_Tsch_crit','T / T_Schw(Mcrit)','temperature'),('heat_capacity_normalized','C / (Mcrit c^2 / T_Schw(Mcrit))','heat_capacity'),('y_plus','Horizons / rs','horizons'),('K_max_m4','Kmax / K0','curvature')]:
            fig,ax=plt.subplots(figsize=(9,5.5))
            for j,s in enumerate(shapes):
                for path,ls in [('fixed_K_alpha','-'),('autosimilar','--')]:
                    if field=='heat_capacity_normalized' and path=='autosimilar': continue
                    g=[r for r in rows if r['model']==s.name and r['path']==path and r[field]!='']; xx=[r['x'] for r in g]; yy=[r[field]/K0 if field=='K_max_m4' else r[field] for r in g]
                    if field=='heat_capacity_normalized':
                        for sign in ('positive','negative'):
                            z=[r for r in g if r['heat_capacity_status']==sign]; ax.plot([r['x'] for r in z],[r[field] for r in z],label=s.name if sign=='positive' else None,ls='-' if sign=='positive' else ':',color=f'C{j}')
                    else:
                        ax.plot(xx,yy,ls=ls,color=f'C{j}',label=s.name+' '+('fixed K' if ls=='-' else 'auto'))
                        if field=='y_plus': ax.plot(xx,[r['y_minus'] for r in g],ls=':',color=f'C{j}',alpha=.7)
            ax.axvline(1,color='gray',ls=':'); ax.set_xscale('log')
            if field in ('temperature','y_plus'): ax.set_xlim(.8,2)
            if field=='heat_capacity_normalized': ax.set_yscale('symlog',linthresh=.01); ax.axhline(0,color='gray',ls=':'); ax.set_xlim(.999,1.3)
            if field=='K_max_m4': ax.set_yscale('log')
            ax.set(xlabel='M / Mcrit (fixed-K reference)',ylabel=label,title='Alpha V2 | '+suffix); ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=6,ncol=2); fig.tight_layout(); fig.savefig(out/(P+suffix+'.png'),dpi=160); plt.close(fig)
    (out/(P+'summary.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Alpha V2 / Step 19 | static mass sequences'); print('K0 [m^-4]:',K0)
    for r in critical: print(r['model'], 'Mcrit/Msun=',format(r['Mcrit_solar'],'.9g'),'Mpeak/Mcrit=',format(r['x_temperature_max'],'.9g'),'Tmax/Tsch(Mcrit)=',format(r['Tmax_over_Tsch_Mcrit'],'.9g'),'x_join=',format(r['x_exact_Schw_exterior_horizon'],'.9g'))
    print(json.dumps(report,indent=2))
    for r in failed[:30]: print('FAIL',r)
    return int(bool(failed))
if __name__=='__main__': raise SystemExit(main())
