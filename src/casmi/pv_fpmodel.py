"""FPNet prvsiyan (спектр → 6 930-битный фингерпринт) и опубликованный скрипт его обучения — перенос для WP8a.

Источник: публичный ноутбук Kaggle prvsiyan «Analog Propagation - CASMI 2026 baseline»
(kaggle.com/code/prvsiyan/analog-propagation-casmi-2026-baseline), Apache License 2.0
(https://www.apache.org/licenses/LICENSE-2.0). Перенесены дословно: модуль fpmodel (ячейка «Spectrum -> molecular
fingerprint model») и TRAIN_SCRIPT_SRC (приложение «how the fingerprint model was trained»); это те же FPNet и
prep_peaks, что в pv_fp.py движка Engine 2 E006, так что чекпойнты загружаются его load_fp_models без правок.
Изменения относительно оригинала (Apache-2.0, п. 4b), строки помечены «# изм.»:
  - fpmodel и TRAIN_SCRIPT_SRC объединены в один модуль (fpmodel.X → X), main принимает argv;
  - Data(val_key=…) / --val_key: маска контроля берётся из spec.npz по имени (is_val_f<k> — holdout-модели WP8b);
  - добавлены export_checkpoint (лучший чекпойнт без состояния оптимизатора — файл для инференса), val_history и best_from_log
    (разбор строк контроля hardneg-top1 из лога);
  - main пишет в W&B (casmi.tracking, только запись; без $CASMI_WANDB, без wandb или без casmi/tracking.py — ничего):
    шаги train/{bce, ctr, top1, lr, elapsed_s, spec_per_s}, контроль val/{bce, hardneg_top1, best} на шаге чекпойнта
    (VAL step N → N + 1), итог (лучший hardneg-top1 и его шаг, размеры); группа $CASMI_WANDB_GROUP (по умолчанию pvfp),
    прогон — имя файла --out без расширения; ключи — как у scripts/wandb_backfill.py (pvfp_specs).
Архитектура, предобработка пиков, батчи и merge-аугментация, потери (BCE + контраст f·z против 63 изомеров ±10 ppm),
расписание и выбор чекпойнта по hardneg-top1 — без изменений.

Данные — scripts/build_pv_fpdata.py (ds/spec.npz, up_train/fp_meta.pkl, pool_*), кернел — scripts/prepare_kaggle_pvfp.py.
Обучение: python -m casmi.pv_fpmodel --spec ds/spec.npz --fpdir up_train --pooldir . --out fp.pt --merge_p 0  (single)
          python -m casmi.pv_fpmodel … --merge_p 0.6                                                     (merged)
"""
import math, os, pickle, re, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


# =============================================================================================
# fpmodel (prvsiyan): "Spectrum -> molecular fingerprint model (CSI:FingerID-style neural ranker)."
# =============================================================================================
MAX_PEAKS = 128
ADDUCT_LIST = ["[M+H]+","[M+NH4]+","[M+Na]+","[M+K]+","[M-H2O+H]+","[M-2H2O+H]+","[M]+",
               "[M-H]-","[M-H2O-H]-","[M+CH2O2-H]-","[M+C2H4O2-H]-","[M+Cl]-","[M]-",
               "[M+2H]2+","[M-2H]-","[2M+H]+","[2M+Na]+","[2M+NH4]+","[2M-H]-","[2M+K]+",
               "[2M+CH2O2-H]-","[2M+C2H4O2-H]-","[2M+Na-2H]-","[M+Na-2H]-","[M-H2O]+","<unk>"]
ADDUCT_IX = {a:i for i,a in enumerate(ADDUCT_LIST)}
INSTR_LIST = ["timsTOF","Orbitrap","QTOF","IT","other"]
INSTR_IX = {a:i for i,a in enumerate(INSTR_LIST)}

def instr_family(s):
    if s is None: return 4
    t = str(s).lower()
    if 'timstof' in t: return 0
    if 'orbitrap' in t or 'qft' in t or 'ftms' in t or 'hybrid ft' in t or 'itft' in t or 'exactive' in t: return 1
    if 'tof' in t: return 2
    if 'trap' in t or 'qq' in t: return 3
    return 4

def prep_peaks(mz, inten, prec_mz, max_peaks=MAX_PEAKS, floor=1e-3, win=50.0, per_win=8):
    """Filter -> window-diversified top-N -> sort by m/z. Returns (mz, sqrt-intensity)."""
    mz = np.asarray(mz, np.float64); it = np.asarray(inten, np.float64)
    if len(mz)==0: return np.zeros(0,np.float32), np.zeros(0,np.float32)
    keep = (mz <= prec_mz + 1.5)
    mz, it = mz[keep], it[keep]
    if len(mz)==0: return np.zeros(0,np.float32), np.zeros(0,np.float32)
    mx = it.max()
    if mx <= 0: return np.zeros(0,np.float32), np.zeros(0,np.float32)
    keep = it >= floor*mx
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        # keep the top `per_win` peaks inside each `win` Da bucket, then global top-N
        order = np.argsort(-it)
        bucket = (mz//win).astype(np.int64)
        cnt = {}; sel=[]
        for i in order:
            b = bucket[i]; c = cnt.get(b,0)
            if c < per_win: cnt[b]=c+1; sel.append(i)
        sel = np.array(sel)
        if len(sel) > max_peaks:
            sel = sel[np.argsort(-it[sel])[:max_peaks]]
        elif len(sel) < max_peaks:
            rest = np.array([i for i in order if i not in set(sel.tolist())])
            need = max_peaks-len(sel)
            if len(rest): sel = np.concatenate([sel, rest[:need]])
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    v = np.sqrt(it/it.max())
    return mz.astype(np.float32), v.astype(np.float32)

class SinEmb(nn.Module):
    """Log-spaced sinusoidal embedding for m/z values (Voronov et al.)."""
    def __init__(self, dim, lo=-2.0, hi=3.2, power=1.0):
        super().__init__()
        n = dim//2
        wav = torch.pow(10.0, (hi-lo)*torch.pow(torch.linspace(0,1,n), power) + lo)
        self.register_buffer('inv', (2*math.pi)/wav)
    def forward(self, x):                      # x: (...,)
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], -1)

class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__(); self.h=h
        self.n1=nn.LayerNorm(d); self.qkv=nn.Linear(d,3*d); self.o=nn.Linear(d,d)
        self.n2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,4*d), nn.GELU(), nn.Dropout(drop), nn.Linear(4*d,d))
        self.drop=nn.Dropout(drop)
    def forward(self, x, pad):
        B,N,D=x.shape; y=self.n1(x)
        q,k,v = self.qkv(y).view(B,N,3,self.h,D//self.h).permute(2,0,3,1,4)
        m = (~pad)[:,None,None,:]                       # True = attend
        a = F.scaled_dot_product_attention(q,k,v, attn_mask=m)
        x = x + self.drop(self.o(a.transpose(1,2).reshape(B,N,D)))
        return x + self.drop(self.ff(self.n2(x)))

class FPNet(nn.Module):
    def __init__(self, nbits, d=512, layers=6, heads=8, drop=0.1):
        super().__init__()
        self.d=d
        self.mz_emb  = SinEmb(d)
        self.nl_emb  = SinEmb(d)
        self.pk = nn.Linear(2*d+1, d)
        self.prec_emb = SinEmb(d)
        self.ad = nn.Embedding(len(ADDUCT_LIST), d)
        self.ins = nn.Embedding(len(INSTR_LIST), d)
        self.gl = nn.Linear(d+3, d)
        self.blocks = nn.ModuleList([Block(d,heads,drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2*d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))
    def forward(self, mz, it, pad, prec, ad, ins, ce, mode):
        B,N = mz.shape
        nl = (prec[:,None] - mz).clamp(min=0)
        p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], -1))
        g = self.gl(torch.cat([self.prec_emb(prec),
                               (ce/100.0).unsqueeze(-1), mode.unsqueeze(-1),
                               torch.log1p(prec).unsqueeze(-1)/10.0], -1)) + self.ad(ad) + self.ins(ins)
        x = torch.cat([g.unsqueeze(1), p], 1)
        pad = torch.cat([torch.zeros(B,1,dtype=torch.bool,device=pad.device), pad], 1)
        for b in self.blocks: x = b(x, pad)
        x = self.norm(x)
        cls = x[:,0]
        msk = (~pad[:,1:]).float().unsqueeze(-1)
        mean = (x[:,1:]*msk).sum(1)/msk.sum(1).clamp(min=1)
        return self.head(torch.cat([cls, mean], -1))


# =============================================================================================
# TRAIN_SCRIPT_SRC (prvsiyan):
# Spectrum->fingerprint training with BCE + hard-negative contrastive ranking loss.
# Ranking score is f_cand . z (exact Bayes log-likelihood up to a candidate-independent constant).
# =============================================================================================
def dev_of():
    if torch.cuda.is_available(): return 'cuda'
    if torch.backends.mps.is_available(): return 'mps'
    return 'cpu'

class Data:
    def __init__(self, spec='ds/spec.npz', fpdir='up_train', pooldir='.', device='cpu', pool_on_gpu=True,
                 val_key='is_val'):   # изм.: val_key
        z=np.load(spec)
        self.off=z['off']; self.mz=z['mz']; self.it=z['it']; self.prec=z['prec']
        self.ad=z['ad'].astype(np.int64); self.ins=z['ins'].astype(np.int64)
        self.ce=z['ce']; self.mode=z['mode']; self.six=z['six']; self.is_val=z[val_key]   # изм.: z['is_val']
        m=pickle.load(open(f'{fpdir}/fp_meta.pkl','rb')); self.nbits=m['nbits']; self.skeys=m['keys']
        pm=pickle.load(open(f'{pooldir}/pool_meta.pkl','rb'))
        self.pmass=np.load(f'{pooldir}/pool_mass.npy')
        PFP=np.unpackbits(np.load(f'{pooldir}/pool_fp.npy'),axis=1)[:, :self.nbits]
        self.pkeys=pm['keys']
        k2p={k:i for i,k in enumerate(self.pkeys)}
        self.s2p=np.array([k2p.get(k,-1) for k in self.skeys], dtype=np.int64)
        self.device=device
        if pool_on_gpu and device=='cuda':
            self.PFP=torch.from_numpy(np.ascontiguousarray(PFP)).to(device)
        else:
            self.PFP=torch.from_numpy(np.ascontiguousarray(PFP))
        # group spectra by structure so training inputs can be MERGED the way test molecules are:
        # the hidden test gives 1-16 spectra per molecule (median 3), but training on single
        # spectra creates a train/test mismatch.
        order=np.argsort(self.six, kind='mergesort')
        s_sorted=self.six[order]
        bounds=np.searchsorted(s_sorted, np.arange(s_sorted.max()+2))
        self._grp_order=order; self._grp_bounds=bounds
        self.tr=np.where(~self.is_val)[0]; self.va=np.where(self.is_val)[0]
        keep = self.s2p[self.six[self.tr]]>=0
        self.tr = self.tr[keep]
        print(f'nbits={self.nbits} pool={len(self.pmass)} train={len(self.tr)} val={len(self.va)}',flush=True)

    def sample_negs(self, pos_pidx, K, ppm=10.0, rng=None):
        m=self.pmass[pos_pidx]; tol=m*ppm/1e6
        lo=np.searchsorted(self.pmass, m-tol,'left'); hi=np.searchsorted(self.pmass, m+tol,'right')
        out=np.empty((len(pos_pidx),K), dtype=np.int64)
        for r,(a,b,p) in enumerate(zip(lo,hi,pos_pidx)):
            n=b-a
            if n<=1: out[r]=rng.integers(0,len(self.pmass),K)   # no isomers -> random decoys
            else:
                c=rng.integers(a,b,K)
                bad=(c==p)
                if bad.any(): c[bad]=np.where(c[bad]+1<b, c[bad]+1, a)
                out[r]=c
        return out

    def peers(self, i, rng, kmax=4):
        """Other spectra of the same structure (for merge augmentation)."""
        s=self.six[i]
        a,b=self._grp_bounds[s], self._grp_bounds[s+1]
        if b-a<=1: return [i]
        cand=self._grp_order[a:b]
        k=int(rng.integers(2, min(kmax, b-a)+1))
        pick=rng.choice(cand, size=min(k,len(cand)), replace=False)
        if i not in pick: pick=np.concatenate([[i], pick[:-1]])
        return list(pick)

    def _merged(self, idxs, maxlen):
        mzs=[]; its=[]
        for j in idxs:
            a,b=self.off[j], min(self.off[j]+maxlen, self.off[j+1])
            mzs.append(self.mz[a:b]); its.append(self.it[a:b])
        mz=np.concatenate(mzs); it=np.concatenate(its)
        o=np.argsort(mz); mz,it=mz[o],it[o]
        keep=np.ones(len(mz),bool)
        for j in range(1,len(mz)):
            if mz[j]-mz[j-1] < 0.005:
                if it[j]>=it[j-1]: keep[j-1]=False
                else: keep[j]=False
        mz,it=mz[keep],it[keep]
        if len(mz)>maxlen:
            top=np.argsort(-it)[:maxlen]; top.sort(); mz,it=mz[top],it[top]
        return mz,it

    def batch(self, ids, K=0, rng=None, ppm=10.0, aug=False, merge_p=0.0):
        B=len(ids); L=MAX_PEAKS   # изм.: fpmodel.MAX_PEAKS
        lens=np.minimum(self.off[ids+1]-self.off[ids], L); N=max(int(lens.max()),1)
        mz=np.zeros((B,N),np.float32); it=np.zeros((B,N),np.float32); pad=np.ones((B,N),bool)
        for r,(i,l) in enumerate(zip(ids,lens)):
            a=self.off[i]; mz[r,:l]=self.mz[a:a+l]; it[r,:l]=self.it[a:a+l]; pad[r,:l]=False
        if merge_p>0 and rng is not None:
            for r,i in enumerate(ids):
                if rng.random()>=merge_p: continue
                pk=self.peers(i,rng)
                if len(pk)<2: continue
                m2,i2=self._merged(pk, N)
                n2=len(m2)
                mz[r,:]=0; it[r,:]=0; pad[r,:]=True
                mz[r,:n2]=m2; it[r,:n2]=i2; pad[r,:n2]=False
        if aug and rng is not None:
            # spectra are noisy measurements; jitter them so the model cannot memorise
            # exact peak patterns of the 276k training structures (the earlier run
            # overfit hard: val hardneg-top1 peaked at 0.46 then decayed to 0.13).
            keep = rng.random((B,N)) > rng.uniform(0.0, 0.30, size=(B,1))   # peak dropout
            pad = pad | (~keep)
            it = it * np.exp(rng.normal(0.0, 0.25, size=(B,N))).astype(np.float32)  # intensity jitter
            mz = mz * (1.0 + rng.normal(0.0, 5e-6, size=(B,N))).astype(np.float32)  # m/z jitter (~5 ppm)
            allpad = pad.all(1)
            if allpad.any(): pad[allpad,0]=False
        d=self.device; T=lambda x: torch.as_tensor(x,device=d)
        ce=np.where(self.ce[ids]<0,25.0,self.ce[ids]).astype(np.float32)
        inp=(T(mz),T(it),T(pad),T(self.prec[ids]),T(self.ad[ids]),T(self.ins[ids]),T(ce),T(self.mode[ids]))
        pos=self.s2p[self.six[ids]]
        cand=None
        if K>0:
            negs=self.sample_negs(pos,K,ppm,rng)
            cand=np.concatenate([pos[:,None],negs],1)         # (B,K+1), col 0 = positive
            cand=torch.as_tensor(cand, device=self.PFP.device)
        ypos=self.PFP[torch.as_tensor(pos, device=self.PFP.device)].to(d).float()
        return inp, ypos, cand

def main(argv=None):   # изм.: argv
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=80000); ap.add_argument('--bs',type=int,default=256)
    ap.add_argument('--lr',type=float,default=3e-4); ap.add_argument('--d',type=int,default=512)
    ap.add_argument('--layers',type=int,default=6); ap.add_argument('--K',type=int,default=63)
    ap.add_argument('--lam',type=float,default=1.0); ap.add_argument('--warm',type=int,default=2000)
    ap.add_argument('--out',default='fp_model.pt'); ap.add_argument('--resume',default='')
    ap.add_argument('--val_every',type=int,default=2000); ap.add_argument('--max_minutes',type=float,default=1e9)
    ap.add_argument('--seed',type=int,default=7)
    ap.add_argument('--merge_p',type=float,default=0.6)
    ap.add_argument('--spec',default='ds/spec.npz'); ap.add_argument('--fpdir',default='up_train'); ap.add_argument('--pooldir',default='.')
    ap.add_argument('--val_key',default='is_val')   # изм.: маска контроля из spec.npz
    a=ap.parse_args(argv)   # изм.: argv
    wb=Track.from_env(a)   # изм.: W&B — до данных и сидов (их генераторы не трогает)
    dev=dev_of(); print('device',dev,flush=True)
    D=Data(a.spec,a.fpdir,a.pooldir,device=dev,val_key=a.val_key)   # изм.: val_key
    model=FPNet(D.nbits,d=a.d,layers=a.layers).to(dev)   # изм.: fpmodel.FPNet
    print('params %.1fM'%(sum(p.numel() for p in model.parameters())/1e6),flush=True)
    torch.manual_seed(a.seed)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01,betas=(0.9,0.98))
    scaler=torch.amp.GradScaler('cuda') if dev=='cuda' else None
    start=0
    if a.resume and os.path.exists(a.resume):
        ck=torch.load(a.resume,map_location=dev); model.load_state_dict(ck['model'])
        try: opt.load_state_dict(ck['opt'])
        except Exception: pass
        start=ck['step']; print('resume',start,flush=True)
    def lr_at(s):
        if s<a.warm: return a.lr*s/max(1,a.warm)
        p=(s-a.warm)/max(1,a.steps-a.warm); return a.lr*(0.02+0.98*0.5*(1+math.cos(math.pi*min(p,1.0))))
    rng=np.random.default_rng(a.seed)
    t0=time.time(); rb=rc=racc=0.0; nr=0
    best_val=-1.0   # keep the checkpoint that generalises best, not the last one
    def save(step):
        torch.save({'model':model.state_dict(),'opt':opt.state_dict(),'step':step,
                    'nbits':D.nbits,'d':a.d,'layers':a.layers}, a.out)
    for step in range(start,a.steps):
        for g in opt.param_groups: g['lr']=lr_at(step)
        ids=rng.choice(D.tr,size=a.bs,replace=False)
        inp,ypos,cand = D.batch(ids,K=a.K,rng=rng,aug=True,merge_p=a.merge_p)
        opt.zero_grad(set_to_none=True)
        ctx = torch.autocast('cuda',dtype=torch.float16) if dev=='cuda' else torch.autocast('mps',dtype=torch.float16) if dev=='mps' else torch.autocast('cpu',enabled=False)
        with ctx:
            z=model(*inp)
        z=z.float()
        lb=F.binary_cross_entropy_with_logits(z,ypos)
        FPc=D.PFP[cand].to(z.device).float()                     # (B,K+1,nbits)
        raw=torch.bmm(FPc, z.unsqueeze(-1)).squeeze(-1)          # (B,K+1) = f.z  (exact Bayes LL up to const)
        # centre within the example: subtracting (mean_c f_c).z is a per-example constant,
        # so the ranking is untouched, but the magnitudes stay small enough for a stable softmax.
        sc=(raw - raw.mean(dim=1, keepdim=True)) / math.sqrt(D.nbits)
        tgt=torch.zeros(len(ids),dtype=torch.long,device=z.device)
        lc=F.cross_entropy(sc,tgt)
        loss=lb+a.lam*lc
        if not torch.isfinite(loss):
            print(f'  non-finite loss at step {step}; skipping', flush=True)
            opt.zero_grad(set_to_none=True); continue
        if scaler is not None:
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update()
        else:
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        rb+=lb.item(); rc+=lc.item(); racc+=(sc.argmax(1)==0).float().mean().item(); nr+=1
        if step%200==0:
            el=time.time()-t0
            print(f'step {step} bce {rb/max(nr,1):.4f} ctr {rc/max(nr,1):.4f} top1 {racc/max(nr,1):.3f} lr {lr_at(step):.2e} {el:.0f}s {(step-start+1)*a.bs/max(el,1):.0f} spec/s',flush=True)
            wb.log({'train/bce':rb/max(nr,1),'train/ctr':rc/max(nr,1),'train/top1':racc/max(nr,1),'train/lr':lr_at(step),
                    'train/elapsed_s':el,'train/spec_per_s':(step-start+1)*a.bs/max(el,1)},step=step)   # изм.: W&B
            rb=rc=racc=0.0; nr=0
        if (step+1)%a.val_every==0:
            model.eval(); vb=[];vacc=[]
            with torch.no_grad():
                vids=rng.choice(D.va,size=min(2048,len(D.va)),replace=False)
                for s in range(0,len(vids),128):
                    ii=vids[s:s+128]
                    pos=D.s2p[D.six[ii]]
                    if (pos<0).any(): ii=ii[pos>=0]
                    if len(ii)==0: continue
                    inp,ypos,cand=D.batch(ii,K=a.K,rng=rng,merge_p=a.merge_p)
                    z=model(*inp).float()
                    vb.append(F.binary_cross_entropy_with_logits(z,ypos).item())
                    FPc=D.PFP[cand].to(z.device).float()
                    raw=torch.bmm(FPc,z.unsqueeze(-1)).squeeze(-1)
                    sc=(raw-raw.mean(dim=1,keepdim=True))/math.sqrt(D.nbits)
                    vacc.append((sc.argmax(1)==0).float().mean().item())
            va=float(np.mean(vacc))
            print(f'  VAL step {step} bce {np.mean(vb):.4f} hardneg-top1 {va:.3f}'
                  + ('  <- best' if va>best_val else ''),flush=True)
            if va>best_val: wb.best=(step+1,va)   # изм.: W&B (шаг чекпойнта, как в save)
            wb.log({'val/bce':float(np.mean(vb)),'val/hardneg_top1':va,'val/best':int(va>best_val)},
                   step=step+1)   # изм.: W&B (контроль после step+1 шагов)
            model.train()
            if va>best_val:
                best_val=va; save(step+1)          # only overwrite when validation improves
        if (time.time()-t0)/60>a.max_minutes:
            print('time budget reached; keeping best-val checkpoint',flush=True); break
    print('done. best hardneg-top1 = %.3f'%best_val,flush=True)
    wb.done(D, model)   # изм.: W&B


# ---------------------------------------------------------------------------------------------
# добавлено (WP8a): файл для инференса
# ---------------------------------------------------------------------------------------------
CKPT_KEYS = ("model", "step", "nbits", "d", "layers")


class Track:
    """W&B-прогон main (casmi.tracking: offline в WANDB_DIR). Без $CASMI_WANDB, без wandb или без casmi/tracking.py
    (кернел данных встраивает только этот модуль) — пустой; сбой W&B выключает логирование, а не обучение."""

    def __init__(self, project=None, name="", config=None, group="pvfp"):
        self.run, self.best = None, None
        if not project:
            return
        try:
            from casmi import tracking
            self.run = tracking.init(project, name, config or {}, group=group, tags=["pvfp"])
        except Exception as e:  # noqa: BLE001 — W&B необязателен
            print(f"W&B выключен: {e!r}", flush=True)

    @classmethod
    def from_env(cls, a):
        """Проект $CASMI_WANDB, группа $CASMI_WANDB_GROUP (pvfp), прогон — имя файла --out (fp_merged_ours и т. п.)."""
        return cls(os.environ.get("CASMI_WANDB"), os.path.splitext(os.path.basename(a.out))[0], dict(vars(a)),
                   os.environ.get("CASMI_WANDB_GROUP") or "pvfp")

    def _call(self, method, *args, **kw):
        if self.run is not None:
            try:
                getattr(self.run, method)(*args, **kw)
            except Exception as e:  # noqa: BLE001
                print(f"W&B {method}: {e!r} — логирование выключено", flush=True)
                self.run = None

    def log(self, metrics, step=None):
        self._call("log", metrics, step=step)

    def done(self, D, model):
        """Итог: лучший hardneg-top1 и шаг его чекпойнта, размеры данных и модели."""
        s = {"nbits": D.nbits, "pool": len(D.pmass), "train": len(D.tr), "val": len(D.va),
             "params_m": sum(p.numel() for p in model.parameters()) / 1e6}
        if self.best is not None:
            s.update(best_step=self.best[0], best_hardneg_top1=self.best[1])
        self._call("summary", s)
        self._call("finish")
        self.run = None


_VAL_RE = re.compile(r"VAL step (\d+) bce ([-\d.naif]+) hardneg-top1 ([-\d.naif]+)([^\n]*<- best)?")


def val_history(log_text):
    """Строки «VAL step … bce … hardneg-top1 … [<- best]» лога main → [(шаг, bce, hardneg-top1, лучший)]. Шаг — как
    в логе; чекпойнт сохраняется при каждой отметке «<- best» с step = шаг + 1, так что файл — последняя отметка
    (в логе значения округлены до 0.001: при равенстве в логе отметка надёжнее максимума)."""
    return [(int(s), float(b), float(t), bool(m)) for s, b, t, m in _VAL_RE.findall(log_text)]


def best_from_log(log_text):
    """Последняя отметка «<- best» (её чекпойнт и сохранён) → (шаг чекпойнта, hardneg-top1) или None."""
    h = [x for x in val_history(log_text) if x[3]]
    return (h[-1][0] + 1, h[-1][2]) if h else None


def export_checkpoint(src, dst, **meta):
    """Чекпойнт обучения (save: model, opt, step, nbits, d, layers) → файл для инференса без состояния оптимизатора.
    Ключи — как ждёт load_fp_models движка E006 (nbits, d, layers, model); meta — справка (рецепт, лучший hardneg-top1).
    → сохранённый словарь."""
    ck = torch.load(src, map_location="cpu", weights_only=False)
    out = {k: ck[k] for k in CKPT_KEYS}
    out["model"] = {k: v.detach().cpu().contiguous() for k, v in out["model"].items()}
    out["meta"] = dict(meta)
    torch.save(out, dst)
    return out


if __name__ == "__main__":
    main()
