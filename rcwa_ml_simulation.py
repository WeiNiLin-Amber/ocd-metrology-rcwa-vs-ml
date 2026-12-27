"""
OCD Metrology: RCWA vs Machine Learning
Stack: Air / Layer1 SiO2 (variable, measured) / Layer2 SiN 50 nm / Si substrate
DOE: 3 wafers THK- 85 / BSL 100 / THK+ 115 nm, 30 sites each, 9 TEM reference
Wavelength: 250-800 nm, 220 points
All data simulated from public optical principles. No confidential information.
"""
import numpy as np

wl = np.linspace(250, 800, 220)  # nm

# --- Optical constants (public approximate dispersion) ---
def n_sio2(w): return 1.46 + 4000 / w**2
def n_sin(w):  return 2.02 + 8000 / w**2
def n_si(w):   return 3.8 + 120000 / w**2 + 1j * 0.8 * np.exp(-(w - 250) / 180)

# --- RCWA / transfer-matrix reflectance, normal incidence ---
def reflectance(t_sio2, t_sin=50.0):
    layers = [(1.0, 0), (n_sio2(wl), t_sio2), (n_sin(wl), t_sin), (n_si(wl), 0)]
    M = np.tile(np.eye(2, dtype=complex), (len(wl), 1, 1))
    for (n1, _), (n2, d) in zip(layers[:-1], layers[1:]):
        r = (n1 - n2) / (n1 + n2); t = 2 * n1 / (n1 + n2)
        I = np.empty((len(wl), 2, 2), dtype=complex)
        I[:,0,0]=1/t; I[:,0,1]=r/t; I[:,1,0]=r/t; I[:,1,1]=1/t
        M = np.einsum('wij,wjk->wik', M, I)
        if d:
            delta = 2*np.pi*n2*d/wl
            P = np.zeros((len(wl),2,2), dtype=complex)
            P[:,0,0]=np.exp(1j*delta); P[:,1,1]=np.exp(-1j*delta)
            M = np.einsum('wij,wjk->wik', M, P)
    return np.abs(M[:,1,0] / M[:,0,0])**2

# RCWA library matching: grid 75-125 nm, wider than DOE to avoid edge clipping
grid = np.linspace(75, 125, 501)
library = np.array([reflectance(t) for t in grid])
def rcwa_raw(spectrum):
    return grid[np.argmin(np.mean((library - spectrum)**2, axis=1))]

# --- Mueller matrix, 70 deg incidence ---
def fresnel_stack(t, theta_deg=70):
    theta = np.deg2rad(theta_deg)
    ns = [1.0, n_sio2(wl), n_sin(wl), n_si(wl)]; ds = [0, t, 50, 0]
    thetas = [np.full_like(wl, theta, dtype=complex)]
    for n in ns[1:]: thetas.append(np.arcsin(ns[0]*np.sin(theta)/n))
    out = {}
    for pol in ['s','p']:
        M = np.tile(np.eye(2, dtype=complex), (len(wl),1,1))
        for i in range(3):
            n1,n2 = ns[i],ns[i+1]; th1,th2 = thetas[i],thetas[i+1]
            if pol=='s':
                r=(n1*np.cos(th1)-n2*np.cos(th2))/(n1*np.cos(th1)+n2*np.cos(th2))
                tt=2*n1*np.cos(th1)/(n1*np.cos(th1)+n2*np.cos(th2))
            else:
                r=(n2*np.cos(th1)-n1*np.cos(th2))/(n2*np.cos(th1)+n1*np.cos(th2))
                tt=2*n1*np.cos(th1)/(n2*np.cos(th1)+n1*np.cos(th2))
            I=np.empty((len(wl),2,2),complex)
            I[:,0,0]=1/tt; I[:,0,1]=r/tt; I[:,1,0]=r/tt; I[:,1,1]=1/tt
            M=np.einsum('wij,wjk->wik',M,I)
            d=ds[i+1]
            if d:
                delta=2*np.pi*n2*d*np.cos(th2)/wl
                P=np.zeros((len(wl),2,2),complex)
                P[:,0,0]=np.exp(1j*delta); P[:,1,1]=np.exp(-1j*delta)
                M=np.einsum('wij,wjk->wik',M,P)
        out[pol]=M[:,1,0]/M[:,0,0]
    return out['p'], out['s']

def mueller(t):
    rp, rs = fresnel_stack(t)
    Rp, Rs = np.abs(rp)**2, np.abs(rs)**2
    cross = rp*np.conj(rs)
    M = np.zeros((len(wl),4,4))
    M[:,0,0]=(Rp+Rs)/2; M[:,0,1]=(Rp-Rs)/2; M[:,1,0]=(Rp-Rs)/2; M[:,1,1]=(Rp+Rs)/2
    M[:,2,2]=np.real(cross); M[:,2,3]=np.imag(cross)
    M[:,3,2]=-np.imag(cross); M[:,3,3]=np.real(cross)
    return M / M[:,0,0][:,None,None]  # normalized m11=1

def mueller_features(t):
    M = mueller(t)
    return np.concatenate([M[:,0,1], M[:,2,2], M[:,2,3]])  # m12, m33, m34

# --- ML: Ridge vs Lasso, alpha by leave-one-out CV, PCA 12 ---
train_t = np.linspace(85, 115, 61)
Xtr = np.array([mueller_features(t) for t in train_t]); ytr = train_t
mu = Xtr.mean(0); U,S,Vt = np.linalg.svd(Xtr-mu, full_matrices=False)
def pca(X): return (X-mu) @ Vt[:12].T
Xp = pca(Xtr)

def ridge(X,y,alpha):
    Xm,ym=X.mean(0),y.mean()
    w=np.linalg.solve((X-Xm).T@(X-Xm)+alpha*np.eye(X.shape[1]), (X-Xm).T@(y-ym))
    return w,Xm,ym
def lasso(X,y,alpha,iters=200):
    Xm,ym=X.mean(0),y.mean(); Xc,yc=X-Xm,y-ym; w=np.zeros(X.shape[1])
    for _ in range(iters):
        for j in range(len(w)):
            r=yc-Xc@w+Xc[:,j]*w[j]; rho=Xc[:,j]@r; z=Xc[:,j]@Xc[:,j]
            w[j]=np.sign(rho)*max(abs(rho)-alpha,0)/z if z else 0
    return w,Xm,ym
def predict(model,X):
    w,Xm,ym=model; return (X-Xm)@w+ym

# Selected: Ridge alpha=0.01 for robustness over CV minimum 0.0001
ml_model = ridge(Xp, ytr, alpha=0.01)
def ml_raw(t_or_features):
    f = mueller_features(t_or_features) if np.isscalar(t_or_features) else t_or_features
    return float(predict(ml_model, pca(f[None]))[0])

# --- Calibration ax+b to TEM ---
def calibrate(raw, tem):
    A=np.c_[raw, np.ones(len(raw))]
    a,b=np.linalg.lstsq(A, tem, rcond=None)[0]
    return a,b  # reported = a*raw + b

if __name__ == "__main__":
    for t in [85,100,115]:
        print(t, "RCWA raw", round(float(rcwa_raw(reflectance(t))),2),
              "ML raw", round(ml_raw(t),2))
