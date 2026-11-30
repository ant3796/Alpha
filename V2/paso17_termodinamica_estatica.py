#!/usr/bin/env python3
"""Alpha V2 / Step 17: static Hawking temperature and conditional area entropy.
Run from repository root: python -u V2/paso17_termodinamica_estatica.py --plots
Uses validated Step 16 CSVs without changing them. No first-law, flux,
remnant, or dynamical stability claim. Heat capacity varies M at fixed
DIMENSIONLESS shape parameters (not fixed physical regularization scale).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
import numpy as np
import scipy
from scipy.special import betainc, beta

G = 6.67430e-11
LIGHT = 299792458.0
H = 6.62607015e-34
HBAR = H / (2 * math.pi)
KB = 1.380649e-23
MSUN = 1.98847e30  # adopted reference mass, kg
MASSES = (1., 10., 1e6, 1e9)
BENCH = 1e-4
EPS = (1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2)
ALPHA = {'Alpha_C2_D1': (2,1), 'Alpha_C2_D2': (2,2), 'Alpha_C2_D4': (2,4), 'Alpha_C3_D4': (3,4), 'Alpha_C2_D8': (2,8)}
MODELS = (*ALPHA, 'Hayward', 'Bardeen')
MODES = ('equal_parameter', 'equal_depth')
STEP16_SHA = 'f35d59f82e7097beb8dbc64ef11ed9bf2fcaf542811c7b0e52dd4491d3691778'
PREFIX = 'paso17_termodinamica_estatica_'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def metric(model, y, L):
    """Independent first derivative in y=r/rs. Returns f, df/dy."""
    z = y / L
    if model in ALPHA:
        n, delta = ALPHA[model]
        if z <= (1+delta)**(-1/6):
            c, cp = z*z, 2*z
        elif z >= 1:
            c, cp = 1/z, -1/z**2
        else:
            s = (z**(-6)-1)/delta
            chi = betainc(n+1,n+1,s)
            om = betainc(n+1,n+1,1-s)
            chp = (s*(1-s))**n / beta(n+1,n+1) * (-6*z**(-7)/delta)
            c = om/z + chi*z*z
            cp = -om/z**2 + 2*chi*z + chp*(z*z-1/z)
    elif model == 'Hayward':
        c = z*z/(1+z**3)
        cp = z*(2-z**3)/(1+z**3)**2
    elif model == 'Bardeen':
        c = z*z/(1+z*z)**1.5
        cp = z*(2-z*z)/(1+z*z)**2.5
    else:
        raise ValueError(model)
    return 1-c/L, -cp/L**2


def physical(m_solar, ym, yp, km, kp):
    """km,kp = positive surface gravities / Schwarzschild acceleration."""
    M = m_solar*MSUN
    rs = 2*G*M/LIGHT**2
    ks = LIGHT**2/(2*rs)
    ts = HBAR*ks/(2*math.pi*LIGHT*KB)
    E = M*LIGHT**2
    rp = yp*rs
    A = 4*math.pi*rp**2
    S = KB*LIGHT**3*A/(4*G*HBAR)
    T = kp*ts
    # Along a fixed dimensionless shape: T proportional to 1/M.
    return dict(mass_solar=m_solar, mass_kg=M, rs_m=rs, energy_J=E,
                r_minus_m=ym*rs if ym is not None else '', r_plus_m=rp,
                kappa_minus_m_s2=km*ks if km is not None else '',
                kappa_plus_m_s2=kp*ks, kappa_S_m_s2=ks,
                T_H_K=T, T_S_K=ts, T_ratio=T/ts,
                area_m2=A, area_ratio=yp**2, S_BH_J_K=S,
                S_BH_over_kB=S/KB, S_BH_ratio=yp**2,
                C_fixed_dimensionless_J_K=-E/T,
                C_fixed_dimensionless_over_kB=-E/(T*KB),
                C_fixed_dimensionless_ratio_to_Schw=ts/T)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, default=Path(__file__).resolve().parent/'paso16_comparador_definitivo_resultados.csv')
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--plots', action='store_true')
    args=p.parse_args()
    root=args.reference.parent
    stem='paso16_comparador_definitivo_'
    source={'resultados':args.reference, 'checks':root/(stem+'checks.csv'), 'summary':root/(stem+'summary.json'), 'ajustes':root/(stem+'ajustes.csv'), 'script':root/'paso16_comparador_definitivo.py'}
    for path in source.values():
        if not path.is_file(): raise FileNotFoundError(path)
    hashes={k:digest(v) for k,v in source.items()}
    if hashes['script']!=STEP16_SHA: raise ValueError('Step 16 script SHA-256 differs from validated version')
    summary16=json.loads(source['summary'].read_text(encoding='utf-8-sig'))
    if summary16['status']!='PASS' or summary16['checks']!=1393 or summary16['failed']!=0 or tuple(summary16['epsilon_grid'])!=EPS:
        raise ValueError('Step 16 reference summary is not the validated PASS run')
    checks16=read_csv(source['checks'])
    if len(checks16)!=1393 or len({r['check'] for r in checks16})!=1393 or any(r['status']!='PASS' for r in checks16):
        raise ValueError('Step 16 checks CSV is incomplete or contains failures')
    refs=read_csv(source['resultados']); index={}
    for r in refs:
        key=(r['mode'],r['model'],float(r['epsilon_alpha']))
        if key in index: raise ValueError(f'Duplicate Step 16 key {key}')
        index[key]=r
    expected={(mode,model,eps) for mode in MODES for model in MODELS for eps in EPS}
    if set(index)!=expected or len(refs)!=182: raise ValueError('Step 16 reference coverage mismatch')
    fits16=read_csv(source['ajustes']); fit_index={(r['mode'],r['model'],r['metric']):r for r in fits16}
    if len(fits16)!=56 or len(fit_index)!=56: raise ValueError('Step 16 fit coverage mismatch')
    checks=[]; rows=[]; fits=[]
    def check(name, ok, detail=''):
        checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
    def close(name,a,b,rtol=1e-10,atol=0.):
        check(name,math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=rtol,abs_tol=atol),f'{a:.16g} vs {b:.16g}')
    print('Alpha V2 / Step 17 | static thermodynamics',flush=True)
    print('Step 16 SHA-256 verified:',hashes['script'],flush=True)
    print('Step 16 reference: 182 rows, 1393 PASS checks',flush=True)
    for (mode,model,eps),r in index.items():
        key=f'{mode}/{model}/{eps:.3g}'
        L,ym,yp,km,kp=(float(r[k]) for k in ('scale','y_minus','y_plus','kappa_minus','kappa_plus'))
        fm,dm=metric(model,ym,L); fp,dp=metric(model,yp,L)
        check(key+'/ordered_horizons',0<ym<yp and dm<0<dp)
        close(key+'/inner_root',fm,0.,0.,1e-12); close(key+'/outer_root',fp,0.,0.,1e-12)
        close(key+'/inner_slope',-dm,km,1e-9,1e-12); close(key+'/outer_slope',dp,kp,1e-9,1e-12)
        for mass in MASSES:
            v=physical(mass,ym,yp,km,kp); tag=f'{key}/{mass:g}Msun'
            rows.append(dict(mode=mode,model=model,epsilon_alpha=eps,epsilon_model=float(r['epsilon_model']),scale=L,y_minus=ym,y_plus=yp,kappa_minus_ratio=km,kappa_plus_ratio=kp,**v))
            close(tag+'/temperature_ratio',v['T_ratio'],kp)
            close(tag+'/Schwarzschild_T',v['T_S_K'],HBAR*LIGHT**3/(8*math.pi*G*v['mass_kg']*KB))
            close(tag+'/area_ratio',v['area_m2']/(4*math.pi*v['rs_m']**2),yp**2)
            close(tag+'/entropy_area',v['S_BH_over_kB'],v['area_m2']/(4*G*HBAR/LIGHT**3))
            # Independent finite difference along fixed dimensionless parameters.
            h=1e-5
            plus=physical(mass*(1+h),ym,yp,km,kp); minus=physical(mass*(1-h),ym,yp,km,kp)
            Cnum=(plus['energy_J']-minus['energy_J'])/(plus['T_H_K']-minus['T_H_K'])
            close(tag+'/heat_capacity_derivative',Cnum,v['C_fixed_dimensionless_J_K'],1e-8)
            check(tag+'/positive_T_negative_C',v['T_H_K']>0 and v['C_fixed_dimensionless_J_K']<0)
    for mass in MASSES:
        v=physical(mass,None,1.,None,1.)
        rows.append(dict(mode='reference',model='Schwarzschild',epsilon_alpha='',epsilon_model='',scale='',y_minus='',y_plus=1.,kappa_minus_ratio='',kappa_plus_ratio=1.,**v))
        close(f'Schwarzschild/{mass:g}/entropy',v['S_BH_J_K'],4*math.pi*KB*G*v['mass_kg']**2/(HBAR*LIGHT))
        close(f'Schwarzschild/{mass:g}/capacity',v['C_fixed_dimensionless_J_K'],-2*v['S_BH_J_K'])
    for mode in MODES:
        for model in MODELS:
            for mass in MASSES:
                group=sorted((r for r in rows if r['mode']==mode and r['model']==model and r['mass_solar']==mass and r['epsilon_alpha']<=1e-3),key=lambda r:r['epsilon_alpha'])
                x=np.log([r['epsilon_alpha'] for r in group]); y=np.log([r['T_H_K'] for r in group])
                exponent,b=np.polyfit(x,y,1); r2=1-np.sum((y-exponent*x-b)**2)/np.sum((y-y.mean())**2)
                prior=float(fit_index[(mode,model,'kappa_plus')]['exponent'])
                tag=f'{mode}/{model}/{mass:g}Msun'
                fits.append(dict(mode=mode,model=model,mass_solar=mass,metric='T_H_K',exponent=float(exponent),R2=float(r2),expected=0.5,step16_kappa_plus_exponent=prior,epsilon_min=group[0]['epsilon_alpha'],epsilon_max=group[-1]['epsilon_alpha']))
                close(tag+'/critical_exponent_regression',float(exponent),prior,1e-10,1e-12)
                check(tag+'/critical_exponent_half',abs(exponent-.5)<.025 and r2>.999)
            for eps in EPS:
                g=sorted((r for r in rows if r['mode']==mode and r['model']==model and r['epsilon_alpha']==eps),key=lambda r:r['mass_solar'])
                first=g[0]
                for r in g[1:]:
                    ratio=r['mass_solar']/first['mass_solar']; tag=f'{mode}/{model}/{eps:.3g}/{r["mass_solar"]:g}Msun'
                    close(tag+'/T_mass_scaling',r['T_H_K']/first['T_H_K'],1/ratio)
                    close(tag+'/S_mass_scaling',r['S_BH_J_K']/first['S_BH_J_K'],ratio**2)
                    close(tag+'/C_mass_scaling',r['C_fixed_dimensionless_J_K']/first['C_fixed_dimensionless_J_K'],ratio**2)
    bench=[r for r in rows if r['mass_solar']==10 and (r['mode']=='reference' or r['epsilon_alpha']==BENCH)]
    check('coverage',len(rows)==732 and len(fits)==56 and len(bench)==15)
    check('unique_check_names',len({r['check'] for r in checks})==len(checks))
    args.output.mkdir(parents=True,exist_ok=True)
    for suffix,data in [('resultados',rows),('benchmark',bench),('ajustes',fits),('checks',checks)]:
        write_csv(args.output/(PREFIX+suffix+'.csv'),data)
    failures=[r for r in checks if r['status']!='PASS']
    report=dict(status='FAIL' if failures else 'PASS',checks=len(checks),failed=len(failures),rows=len(rows),fits=len(fits),benchmark_rows=len(bench),masses_solar=list(MASSES),epsilon_grid=list(EPS),source_sha256=hashes,script_sha256=digest(Path(__file__)),constants=dict(G=G,c=LIGHT,h=H,k_B=KB,M_sun=MSUN),versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),assumptions=['Static spherical metric with time normalized at infinity; standard semiclassical Killing-horizon temperature.','S_BH is an assumed area-law diagnostic, not a derivation of entropy for an unknown action.','Heat capacity varies M with dimensionless parameters fixed, not with fixed physical regularization scale.','No first-law closure, luminosity, evaporation trajectory, or remnant claim.'])
    if args.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        report['versions']['matplotlib']=matplotlib.__version__
        for mode in MODES:
            for field,label,logy in [('T_ratio','Hawking temperature / Schwarzschild',True),('S_BH_ratio','Area-law entropy / Schwarzschild',False),('C_fixed_dimensionless_ratio_to_Schw','Heat capacity / Schwarzschild (fixed dimensionless)',True)]:
                fig,ax=plt.subplots(figsize=(9,5.5))
                for model in MODELS:
                    g=sorted((r for r in rows if r['mode']==mode and r['model']==model and r['mass_solar']==10),key=lambda r:r['epsilon_alpha'])
                    ax.plot([r['epsilon_alpha'] for r in g],[r[field] for r in g],label=model)
                ax.axhline(1,ls='--',color='gray',label='Schwarzschild'); ax.set_xscale('log')
                if logy: ax.set_yscale('log')
                ax.set(xlabel='Alpha relative critical distance',ylabel=label,title=mode+' | 10 solar masses'); ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
                fig.savefig(args.output/(PREFIX+mode+'_'+field+'.png'),dpi=160); plt.close(fig)
    (args.output/(PREFIX+'summary.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    for mode in (*MODES,'reference'):
        print('\n',mode,' | 10 solar masses | epsilon=1e-4 (where applicable)')
        print(f'{"model":18} {"T [K]":>13} {"T/T_S":>12} {"S_BH/S_S":>12} {"C/C_S":>12}')
        for r in bench:
            if r['mode']==mode: print(f'{r["model"]:18} {r["T_H_K"]:13.6e} {r["T_ratio"]:12.6g} {r["S_BH_ratio"]:12.6g} {r["C_fixed_dimensionless_ratio_to_Schw"]:12.6g}')
    print('\n',json.dumps(report,indent=2),flush=True)
    for r in failures: print('FAIL:',r,flush=True)
    return 1 if failures else 0

if __name__=='__main__':
    raise SystemExit(main())
