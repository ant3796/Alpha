#!/usr/bin/env python3
"""Alpha V2 Step 18: conditional horizon first-law and ADM balance.
Uses Step 17/16 validated files read-only. No action, Wald entropy, or dynamics.
Run: python -u V2/paso18_primera_ley.py --plots
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq

P17='paso17_termodinamica_estatica_'; P16='paso16_comparador_definitivo_'; P18='paso18_primera_ley_'
SHA17='4517daa826959c6d651790c8551e15648b8d8b2da2ec7f3d69f8e077d0a4c19e'
G=6.67430e-11; c=299792458.; hbar=6.62607015e-34/(2*math.pi); kb=1.380649e-23; MS=1.98847e30
ALPHA={'Alpha_C2_D1':(2,1),'Alpha_C2_D2':(2,2),'Alpha_C2_D4':(2,4),'Alpha_C3_D4':(3,4),'Alpha_C2_D8':(2,8)}
MODELS=(*ALPHA,'Hayward','Bardeen'); MODES=('equal_parameter','equal_depth'); MASSES=(1.,10.,1e6,1e9)
EPS=(1e-6,2e-6,5e-6,1e-5,2e-5,5e-5,1e-4,2e-4,5e-4,1e-3,2e-3,5e-3,1e-2)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def mu(model,z):
    """Mass fraction and d(mu)/dz, z=r/physical scale. Independent polynomial form."""
    if model in ALPHA:
        n,D=ALPHA[model]
        if z<=(1+D)**(-1/6): return z**3,3*z*z
        if z>=1: return 1.,0.
        s=(z**-6-1)/D
        if n==2: a=s**3*(10+s*(-15+6*s)); ap=30*s*s*(1-s)**2
        else: a=s**4*(35+s*(-84+s*(70-20*s))); ap=140*s**3*(1-s)**3
        return 1+a*(z**3-1),3*z*z*a+(z**3-1)*ap*(-6*z**-7/D)
    if model=='Hayward': return z**3/(1+z**3),3*z*z/(1+z**3)**2
    if model=='Bardeen': return z**3/(1+z*z)**1.5,3*z*z/(1+z*z)**2.5
    if model=='Schwarzschild': return 1.,0.
    raise ValueError(model)

def outer(model,L,zc):
    if model=='Schwarzschild': return 1.
    f=lambda z: 1-mu(model,z)[0]/(z*L)
    return L*brentq(f,zc,max(4.,2/L+2),xtol=5e-15,rtol=1e-15)

def deriv(fun,h): return (-fun(2*h)+8*fun(h)-8*fun(-h)+fun(-2*h))/(12*h)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--reference',type=Path,default=Path(__file__).resolve().parent/(P17+'resultados.csv')); ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent); ap.add_argument('--plots',action='store_true'); a=ap.parse_args()
    root=a.reference.parent; out=a.output
    s17={k:root/(P17+k+'.csv') for k in ('resultados','checks','ajustes','benchmark')}; s17.update(summary=root/(P17+'summary.json'),script=root/'paso17_termodinamica_estatica.py'); s17['resultados']=a.reference
    s16={k:root/(P16+k+'.csv') for k in ('resultados','checks','ajustes')}; s16.update(summary=root/(P16+'summary.json'),script=root/'paso16_comparador_definitivo.py')
    hashes17={k:sha(v) for k,v in s17.items()}; hashes16={k:sha(v) for k,v in s16.items()}
    summary=json.loads(s17['summary'].read_text(encoding='utf-8-sig'))
    if hashes17['script']!=SHA17 or summary['script_sha256']!=SHA17: raise ValueError('Step 17 script integrity mismatch')
    if hashes16!=summary['source_sha256']: raise ValueError('Step 16 source hash mismatch against Step 17 manifest')
    if (summary['status'],summary['checks'],summary['failed'],summary['rows'],summary['fits'])!=('PASS',7038,0,732,56): raise ValueError('Step 17 summary invalid')
    oldchecks=read(s17['checks']); old=read(s17['resultados']); oldfits=read(s17['ajustes']); oldbench=read(s17['benchmark'])
    if len(oldchecks)!=7038 or len({r['check'] for r in oldchecks})!=7038 or any(r['status']!='PASS' for r in oldchecks): raise ValueError('Step 17 checks invalid')
    expected={(mo,m,e,M) for mo in MODES for m in MODELS for e in EPS for M in MASSES}|{('reference','Schwarzschild',0.,M) for M in MASSES}
    key=lambda r:(r['mode'],r['model'],float(r['epsilon_alpha'] or 0),float(r['mass_solar']))
    idx={key(r):r for r in old}
    if len(old)!=732 or set(idx)!=expected: raise ValueError('Step 17 coverage invalid')
    if len(oldbench)!=15 or any(idx.get(key(r))!=r for r in oldbench): raise ValueError('Step 17 benchmark mismatch')
    if len(oldfits)!=56 or len({(r['mode'],r['model'],r['mass_solar']) for r in oldfits})!=56: raise ValueError('Step 17 fits invalid')
    prior=read(s16['resultados']); geo={(r['mode'],r['model'],float(r['epsilon_alpha'])):r for r in prior}
    if len(prior)!=182 or len(geo)!=182: raise ValueError('Step 16 coverage invalid')
    checks=[]; rows=[]; shape_rows=[]; loops=[]; cache={}
    def check(name,ok,detail=''): checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
    def close(name,x,y,rtol=2e-10,atol=2e-12): check(name,math.isfinite(x) and math.isfinite(y) and math.isclose(x,y,rel_tol=rtol,abs_tol=atol),f'{x:.16g} vs {y:.16g}')
    for (mode,model,eps,Msol),r in idx.items():
        tag=f'{mode}/{model}/{eps:g}/{Msol:g}Msun'; M=Msol*MS; E=M*c*c; rs=2*G*M/c**2
        y=float(r['y_plus']); kp=float(r['kappa_plus_ratio']); T=float(r['T_H_K']); S=float(r['S_BH_J_K']); ref=model=='Schwarzschild'
        close(tag+'/E',float(r['energy_J']),E,2e-12,0); close(tag+'/radius',float(r['r_plus_m']),y*rs,2e-12,0)
        close(tag+'/T',T,kp*hbar*c**3/(8*math.pi*G*M*kb),2e-11,0); close(tag+'/S',S,kb*c**3*math.pi*(y*rs)**2/(G*hbar),2e-12,0)
        if not ref:
            g=geo[(mode,model,eps)]; L=float(g['scale']); zc=float(g['y_min'])/L; depth=-float(g['f_min']); z=y/L
            close(tag+'/step16_y',y,float(g['y_plus'])); close(tag+'/step16_kappa',kp,float(g['kappa_plus'])); close(tag+'/step16_scale',float(r['scale']),L)
            muv,muz=mu(model,z); u=muz/L
            close(tag+'/mass_horizon',muv,y); close(tag+'/slope',kp,(1-u)/y,2e-9,1e-12)
        else: L=1.; zc=0.; depth=1.; z=y; u=0.
        geomkey=(mode,model,eps)
        if geomkey not in cache:
            if ref: ext=err=0.
            else:
                ext,err=quad(lambda zz:mu(model,zz)[1],z,1. if model in ALPHA else np.inf,epsabs=1e-12,epsrel=1e-11)
            close(str(geomkey)+'/exterior_integral',ext,1-y,1e-9,2e-12)
            check(str(geomkey)+'/quadrature_error',err<1e-9,str(err))
            dy=-u/kp
            step=min(1e-4,depth*.04)
            paths=[('fixed_dimensionless',1.),('fixed_physical_scale',0.)] if not ref else [('Schwarzschild',1.)]
            if model in ALPHA: paths.append(('fixed_K_alpha',1/3))
            vals=[]
            for path,p in paths:
                dr=y+(p-1)*dy
                thermal=kp*y*dr; pressure=u*dr; outside=1-dr
                if ref: Y=lambda x: math.exp(x)
                else: Y=lambda x: math.exp(x)*outer(model,L*math.exp((p-1)*x),zc)
                # finite differences of physical radius, area and exterior mass; normalized at M0.
                hn=step/2; drnum=deriv(Y,hn); dAnum=deriv(lambda x:Y(x)**2,hn); dXnum=deriv(lambda x:math.exp(x)-Y(x),hn)
                drcoarse=deriv(Y,step)
                tnum=.5*kp*dAnum
                close(str(geomkey)+'/'+path+'/dR_fd',drnum,dr,3e-5,2e-6)
                close(str(geomkey)+'/'+path+'/fd_refinement',drnum,drcoarse,3e-5,2e-6)
                close(str(geomkey)+'/'+path+'/heat_fd',tnum,thermal,3e-5,2e-6)
                close(str(geomkey)+'/'+path+'/exterior_fd',dXnum,outside,3e-5,2e-6)
                vals.append((path,p,dr,thermal,pressure,outside,drnum,tnum,dXnum))
            if not ref:
                # Independent variation of physical scale at fixed ADM mass, d ln ell=1.
                f=lambda x:outer(model,L*math.exp(x),zc)
                dyn=deriv(f,step/2); tn=.5*kp*deriv(lambda x:f(x)**2,step/2)
                close(str(geomkey)+'/shape_dR_fd',dyn,dy,3e-5,2e-6)
                close(str(geomkey)+'/shape_thermal_fd',tn,kp*y*dy,3e-5,2e-6)
                close(str(geomkey)+'/shape_local',kp*y*dy+u*dy,dy)
                close(str(geomkey)+'/shape_ADM',kp*y*dy+u*dy-dy,0.,0.,1e-10)
                shape_rows.append(dict(mode=mode,model=model,epsilon_alpha=eps,y_plus=y,dR_over_rs_dln_scale=dy,thermal_over_E=kp*y*dy,minus_p_dV_over_E=u*dy,dE_ext_over_E=-dy,ADM_residual=kp*y*dy+u*dy-dy,fd_dR=dyn,fd_thermal=tn))
            cache[geomkey]=(ext,vals)
        ext,vals=cache[geomkey]
        # rho_E=c^4/(8pi G r_h^2)*mu_y; E_H=y E; V geometric areal volume.
        radius=y*rs; pressure_Pa=-c**4*u/(8*math.pi*G*radius**2); V=4*math.pi*radius**3/3
        for path,p,dr,thermal,pressure,outside,drnum,tnum,dXnum in vals:
            tt=tag+'/'+path; F=(1-p)*y+p*kp*y*y
            local=dr-thermal-pressure; globalres=1-thermal-pressure-outside
            # compare to independently reconstructed SI expressions, with d/dM along the stated path
            Ts=T*(2*S/y*dr)/E; Pterm=-pressure_Pa*(4*math.pi*radius**2*rs*dr)/E
            close(tt+'/path_formula',thermal,F); close(tt+'/thermal_SI',Ts,thermal,2e-10,2e-12); close(tt+'/pressure_SI',Pterm,pressure,2e-10,2e-12)
            close(tt+'/local_balance',local,0.,0.,1e-9); close(tt+'/ADM_balance',globalres,0.,0.,1e-9)
            close(tt+'/fd_ADM',tnum+u*drnum+dXnum,1.,3e-5,2e-6)
            # General differential of mass profile at fixed areal r: dE_H=T dS + pressure work.
            rows.append(dict(mode=mode,model=model,epsilon_alpha=eps,mass_solar=Msol,path=path,p_scale=p,y_plus=y,kappa_plus_ratio=kp,mu_y_horizon=u,pressure_radial_Pa=pressure_Pa,V_horizon_m3=V,E_ADM_J=E,E_H_J=y*E,E_ext_J=ext*E,E_ext_fraction=ext,dE_H_over_dE_ADM=dr,TdS_over_dE_ADM=thermal,minus_p_dV_over_dE_ADM=pressure,dE_ext_over_dE_ADM=outside,simple_deficit=1-thermal,local_residual=local,ADM_residual=globalres,fd_dR=drnum,fd_thermal=tnum,fd_dE_ext=dXnum))
    # Test non-exactness of dE/T on the two-dimensional family. Rectangular contour:
    # M0->1.1 M0 at eps_a, eps_a->eps_b at fixed M, reverse mass leg at eps_b, close.
    # Units E0/T_S(M0); T_S proportional to 1/M. Numerical quadrature on mass legs.
    for mode in MODES:
        for model in MODELS:
            ea,eb=1e-5,1e-4
            ta=float(idx[(mode,model,ea,10.)]['T_ratio']); tb=float(idx[(mode,model,eb,10.)]['T_ratio'])
            analytic=.5*(1.1**2-1)*(1/ta-1/tb)
            numeric=quad(lambda m:m/ta,1.,1.1)[0]-quad(lambda m:m/tb,1.,1.1)[0]
            close(f'{mode}/{model}/loop_quadrature',numeric,analytic)
            check(f'{mode}/{model}/nonexact_no_work',abs(numeric)>1e-3)
            loops.append(dict(mode=mode,model=model,eps_a=ea,eps_b=eb,mass_ratio=1.1,loop_integral_normalized=numeric,analytic=analytic))
    # Schwarzschild control loop independent of epsilon.
    close('Schwarzschild/loop',quad(lambda m:m,1,1.1)[0]-quad(lambda m:m,1,1.1)[0],0.)
    bench=[r for r in rows if r['mass_solar']==10 and (r['mode']=='reference' or r['epsilon_alpha']==1e-4)]
    check('coverage',len(rows)==1980 and len(shape_rows)==182 and len(loops)==14 and len(bench)==39)
    check('unique_check_names',len({r['check'] for r in checks})==len(checks))
    out.mkdir(parents=True,exist_ok=True)
    for suffix,data in [('resultados',rows),('benchmark',bench),('variacion_escala',shape_rows),('integrabilidad',loops),('checks',checks)]: write(out/(P18+suffix+'.csv'),data)
    failed=[r for r in checks if r['status']!='PASS']; report=dict(status='FAIL' if failed else 'PASS',checks=len(checks),failed=len(failed),rows=len(rows),benchmark_rows=len(bench),scale_variation_rows=len(shape_rows),integrability_loops=len(loops),script_sha256=sha(Path(__file__)),step17_sha256=hashes17,step16_sha256=hashes16,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),assumptions=['Effective Einstein stress tensor, area entropy conditional, static solutions only','E_ext is Misner-Sharp mass difference, not integral of local proper energy','Balances are identities of the effective geometry, not an action-derived thermodynamic first law','Fixed K_alpha path only for Alpha; no evaporation law','Nonzero loop excludes work-free ADM dE/T as an exact entropy differential on the tested two-parameter family'])
    if a.plots:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        report['versions']['matplotlib']=matplotlib.__version__
        for path in ('fixed_dimensionless','fixed_physical_scale','fixed_K_alpha'):
            fig,ax=plt.subplots(figsize=(9,5.5))
            for model in MODELS:
                group=sorted((r for r in rows if r['mode']=='equal_depth' and r['model']==model and r['mass_solar']==10 and r['path']==path),key=lambda r:r['epsilon_alpha'])
                if group: ax.semilogx([r['epsilon_alpha'] for r in group],[r['TdS_over_dE_ADM'] for r in group],label=model)
            ax.axhline(1,color='gray',ls='--',label='Simple first law'); ax.set(xlabel='Alpha relative critical distance',ylabel='T dS_BH / dE_ADM',title=path+' | equal depth'); ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/(P18+path+'.png'),dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5.5)); b=[r for r in bench if r['mode']=='equal_depth' and r['path']=='fixed_dimensionless']; xx=np.arange(len(b)); bottom=np.zeros(len(b))
        for field,label in [('TdS_over_dE_ADM','T dS'),('minus_p_dV_over_dE_ADM','-p dV'),('dE_ext_over_dE_ADM','dE exterior')]:
            v=np.array([r[field] for r in b]); ax.bar(xx,v,bottom=bottom,label=label); bottom+=v
        ax.set_xticks(xx,[r['model'] for r in b],rotation=25,ha='right'); ax.set(ylabel='Contribution / dE_ADM',title='Fixed dimensionless | equal depth | epsilon=1e-4'); ax.legend(); fig.tight_layout(); fig.savefig(out/(P18+'balance.png'),dpi=160); plt.close(fig)
    (out/(P18+'summary.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Alpha V2 / Step 18 | conditional first-law diagnostics'); print('Step 17 validated sources; Step 16 hashes match manifest')
    print('equal_depth | 10 solar masses | epsilon=1e-4 | fixed dimensionless')
    print(f'{"model":18} {"TdS/dE":>12} {"-p dV/dE":>12} {"dEext/dE":>12}')
    for r in bench:
        if r['mode']=='equal_depth' and r['path']=='fixed_dimensionless': print(f'{r["model"]:18} {r["TdS_over_dE_ADM"]:12.8f} {r["minus_p_dV_over_dE_ADM"]:12.8f} {r["dE_ext_over_dE_ADM"]:12.8f}')
    print(json.dumps(report,indent=2));
    for r in failed[:30]: print('FAIL:',r)
    return int(bool(failed))
if __name__=='__main__': raise SystemExit(main())
