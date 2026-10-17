"""Обучение FPNet prvsiyan (WP8a) на Kaggle T4: опубликованный TRAIN_SCRIPT_SRC (casmi.pv_fpmodel, Apache-2.0, встроен) на наших данных; модели по картам, файлы без оптимизатора. Полное косинусное расписание: 92000 шагов (~10.3 ч на T4 при 0.403 с/шаг), стоп по времени 660 мин, лучший чекпойнт выгружается и по ходу (interim_fp_*.pt). Собран scripts/prepare_kaggle_pvfp.py --stage train --long --holdout-fold 0."""
SOURCES = {'casmi/__init__.py': '', 'casmi/pv_fpmodel.py': '"""FPNet prvsiyan (спектр → 6 930-битный фингерпринт) и опубликованный скрипт его обучения — перенос для WP8a.\n\nИсточник: публичный ноутбук Kaggle prvsiyan «Analog Propagation - CASMI 2026 baseline»\n(kaggle.com/code/prvsiyan/analog-propagation-casmi-2026-baseline), Apache License 2.0\n(https://www.apache.org/licenses/LICENSE-2.0). Перенесены дословно: модуль fpmodel (ячейка «Spectrum -> molecular\nfingerprint model») и TRAIN_SCRIPT_SRC (приложение «how the fingerprint model was trained»); это те же FPNet и\nprep_peaks, что в pv_fp.py движка Engine 2 E006, так что чекпойнты загружаются его load_fp_models без правок.\nИзменения относительно оригинала (Apache-2.0, п. 4b), строки помечены «# изм.»:\n  - fpmodel и TRAIN_SCRIPT_SRC объединены в один модуль (fpmodel.X → X), main принимает argv;\n  - Data(val_key=…) / --val_key: маска контроля берётся из spec.npz по имени (is_val_f<k> — holdout-модели WP8b);\n  - добавлены export_checkpoint (лучший чекпойнт без состояния оптимизатора — файл для инференса), val_history и best_from_log\n    (разбор строк контроля hardneg-top1 из лога);\n  - main пишет в W&B (casmi.tracking, только запись; без $CASMI_WANDB, без wandb или без casmi/tracking.py — ничего):\n    шаги train/{bce, ctr, top1, lr, elapsed_s, spec_per_s}, контроль val/{bce, hardneg_top1, best} на шаге чекпойнта\n    (VAL step N → N + 1), итог (лучший hardneg-top1 и его шаг, размеры); группа $CASMI_WANDB_GROUP (по умолчанию pvfp),\n    прогон — имя файла --out без расширения; ключи — как у scripts/wandb_backfill.py (pvfp_specs).\nАрхитектура, предобработка пиков, батчи и merge-аугментация, потери (BCE + контраст f·z против 63 изомеров ±10 ppm),\nрасписание и выбор чекпойнта по hardneg-top1 — без изменений.\n\nДанные — scripts/build_pv_fpdata.py (ds/spec.npz, up_train/fp_meta.pkl, pool_*), кернел — scripts/prepare_kaggle_pvfp.py.\nОбучение: python -m casmi.pv_fpmodel --spec ds/spec.npz --fpdir up_train --pooldir . --out fp.pt --merge_p 0  (single)\n          python -m casmi.pv_fpmodel … --merge_p 0.6                                                     (merged)\n"""\nimport math, os, pickle, re, time, argparse\nimport numpy as np, torch, torch.nn as nn, torch.nn.functional as F\n\n\n# =============================================================================================\n# fpmodel (prvsiyan): "Spectrum -> molecular fingerprint model (CSI:FingerID-style neural ranker)."\n# =============================================================================================\nMAX_PEAKS = 128\nADDUCT_LIST = ["[M+H]+","[M+NH4]+","[M+Na]+","[M+K]+","[M-H2O+H]+","[M-2H2O+H]+","[M]+",\n               "[M-H]-","[M-H2O-H]-","[M+CH2O2-H]-","[M+C2H4O2-H]-","[M+Cl]-","[M]-",\n               "[M+2H]2+","[M-2H]-","[2M+H]+","[2M+Na]+","[2M+NH4]+","[2M-H]-","[2M+K]+",\n               "[2M+CH2O2-H]-","[2M+C2H4O2-H]-","[2M+Na-2H]-","[M+Na-2H]-","[M-H2O]+","<unk>"]\nADDUCT_IX = {a:i for i,a in enumerate(ADDUCT_LIST)}\nINSTR_LIST = ["timsTOF","Orbitrap","QTOF","IT","other"]\nINSTR_IX = {a:i for i,a in enumerate(INSTR_LIST)}\n\ndef instr_family(s):\n    if s is None: return 4\n    t = str(s).lower()\n    if \'timstof\' in t: return 0\n    if \'orbitrap\' in t or \'qft\' in t or \'ftms\' in t or \'hybrid ft\' in t or \'itft\' in t or \'exactive\' in t: return 1\n    if \'tof\' in t: return 2\n    if \'trap\' in t or \'qq\' in t: return 3\n    return 4\n\ndef prep_peaks(mz, inten, prec_mz, max_peaks=MAX_PEAKS, floor=1e-3, win=50.0, per_win=8):\n    """Filter -> window-diversified top-N -> sort by m/z. Returns (mz, sqrt-intensity)."""\n    mz = np.asarray(mz, np.float64); it = np.asarray(inten, np.float64)\n    if len(mz)==0: return np.zeros(0,np.float32), np.zeros(0,np.float32)\n    keep = (mz <= prec_mz + 1.5)\n    mz, it = mz[keep], it[keep]\n    if len(mz)==0: return np.zeros(0,np.float32), np.zeros(0,np.float32)\n    mx = it.max()\n    if mx <= 0: return np.zeros(0,np.float32), np.zeros(0,np.float32)\n    keep = it >= floor*mx\n    mz, it = mz[keep], it[keep]\n    if len(mz) > max_peaks:\n        # keep the top `per_win` peaks inside each `win` Da bucket, then global top-N\n        order = np.argsort(-it)\n        bucket = (mz//win).astype(np.int64)\n        cnt = {}; sel=[]\n        for i in order:\n            b = bucket[i]; c = cnt.get(b,0)\n            if c < per_win: cnt[b]=c+1; sel.append(i)\n        sel = np.array(sel)\n        if len(sel) > max_peaks:\n            sel = sel[np.argsort(-it[sel])[:max_peaks]]\n        elif len(sel) < max_peaks:\n            rest = np.array([i for i in order if i not in set(sel.tolist())])\n            need = max_peaks-len(sel)\n            if len(rest): sel = np.concatenate([sel, rest[:need]])\n        mz, it = mz[sel], it[sel]\n    o = np.argsort(mz)\n    mz, it = mz[o], it[o]\n    v = np.sqrt(it/it.max())\n    return mz.astype(np.float32), v.astype(np.float32)\n\nclass SinEmb(nn.Module):\n    """Log-spaced sinusoidal embedding for m/z values (Voronov et al.)."""\n    def __init__(self, dim, lo=-2.0, hi=3.2, power=1.0):\n        super().__init__()\n        n = dim//2\n        wav = torch.pow(10.0, (hi-lo)*torch.pow(torch.linspace(0,1,n), power) + lo)\n        self.register_buffer(\'inv\', (2*math.pi)/wav)\n    def forward(self, x):                      # x: (...,)\n        a = x.unsqueeze(-1) * self.inv\n        return torch.cat([torch.sin(a), torch.cos(a)], -1)\n\nclass Block(nn.Module):\n    def __init__(self, d, h, drop):\n        super().__init__(); self.h=h\n        self.n1=nn.LayerNorm(d); self.qkv=nn.Linear(d,3*d); self.o=nn.Linear(d,d)\n        self.n2=nn.LayerNorm(d)\n        self.ff=nn.Sequential(nn.Linear(d,4*d), nn.GELU(), nn.Dropout(drop), nn.Linear(4*d,d))\n        self.drop=nn.Dropout(drop)\n    def forward(self, x, pad):\n        B,N,D=x.shape; y=self.n1(x)\n        q,k,v = self.qkv(y).view(B,N,3,self.h,D//self.h).permute(2,0,3,1,4)\n        m = (~pad)[:,None,None,:]                       # True = attend\n        a = F.scaled_dot_product_attention(q,k,v, attn_mask=m)\n        x = x + self.drop(self.o(a.transpose(1,2).reshape(B,N,D)))\n        return x + self.drop(self.ff(self.n2(x)))\n\nclass FPNet(nn.Module):\n    def __init__(self, nbits, d=512, layers=6, heads=8, drop=0.1):\n        super().__init__()\n        self.d=d\n        self.mz_emb  = SinEmb(d)\n        self.nl_emb  = SinEmb(d)\n        self.pk = nn.Linear(2*d+1, d)\n        self.prec_emb = SinEmb(d)\n        self.ad = nn.Embedding(len(ADDUCT_LIST), d)\n        self.ins = nn.Embedding(len(INSTR_LIST), d)\n        self.gl = nn.Linear(d+3, d)\n        self.blocks = nn.ModuleList([Block(d,heads,drop) for _ in range(layers)])\n        self.norm = nn.LayerNorm(d)\n        self.head = nn.Sequential(nn.Linear(2*d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))\n    def forward(self, mz, it, pad, prec, ad, ins, ce, mode):\n        B,N = mz.shape\n        nl = (prec[:,None] - mz).clamp(min=0)\n        p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], -1))\n        g = self.gl(torch.cat([self.prec_emb(prec),\n                               (ce/100.0).unsqueeze(-1), mode.unsqueeze(-1),\n                               torch.log1p(prec).unsqueeze(-1)/10.0], -1)) + self.ad(ad) + self.ins(ins)\n        x = torch.cat([g.unsqueeze(1), p], 1)\n        pad = torch.cat([torch.zeros(B,1,dtype=torch.bool,device=pad.device), pad], 1)\n        for b in self.blocks: x = b(x, pad)\n        x = self.norm(x)\n        cls = x[:,0]\n        msk = (~pad[:,1:]).float().unsqueeze(-1)\n        mean = (x[:,1:]*msk).sum(1)/msk.sum(1).clamp(min=1)\n        return self.head(torch.cat([cls, mean], -1))\n\n\n# =============================================================================================\n# TRAIN_SCRIPT_SRC (prvsiyan):\n# Spectrum->fingerprint training with BCE + hard-negative contrastive ranking loss.\n# Ranking score is f_cand . z (exact Bayes log-likelihood up to a candidate-independent constant).\n# =============================================================================================\ndef dev_of():\n    if torch.cuda.is_available(): return \'cuda\'\n    if torch.backends.mps.is_available(): return \'mps\'\n    return \'cpu\'\n\nclass Data:\n    def __init__(self, spec=\'ds/spec.npz\', fpdir=\'up_train\', pooldir=\'.\', device=\'cpu\', pool_on_gpu=True,\n                 val_key=\'is_val\'):   # изм.: val_key\n        z=np.load(spec)\n        self.off=z[\'off\']; self.mz=z[\'mz\']; self.it=z[\'it\']; self.prec=z[\'prec\']\n        self.ad=z[\'ad\'].astype(np.int64); self.ins=z[\'ins\'].astype(np.int64)\n        self.ce=z[\'ce\']; self.mode=z[\'mode\']; self.six=z[\'six\']; self.is_val=z[val_key]   # изм.: z[\'is_val\']\n        m=pickle.load(open(f\'{fpdir}/fp_meta.pkl\',\'rb\')); self.nbits=m[\'nbits\']; self.skeys=m[\'keys\']\n        pm=pickle.load(open(f\'{pooldir}/pool_meta.pkl\',\'rb\'))\n        self.pmass=np.load(f\'{pooldir}/pool_mass.npy\')\n        PFP=np.unpackbits(np.load(f\'{pooldir}/pool_fp.npy\'),axis=1)[:, :self.nbits]\n        self.pkeys=pm[\'keys\']\n        k2p={k:i for i,k in enumerate(self.pkeys)}\n        self.s2p=np.array([k2p.get(k,-1) for k in self.skeys], dtype=np.int64)\n        self.device=device\n        if pool_on_gpu and device==\'cuda\':\n            self.PFP=torch.from_numpy(np.ascontiguousarray(PFP)).to(device)\n        else:\n            self.PFP=torch.from_numpy(np.ascontiguousarray(PFP))\n        # group spectra by structure so training inputs can be MERGED the way test molecules are:\n        # the hidden test gives 1-16 spectra per molecule (median 3), but training on single\n        # spectra creates a train/test mismatch.\n        order=np.argsort(self.six, kind=\'mergesort\')\n        s_sorted=self.six[order]\n        bounds=np.searchsorted(s_sorted, np.arange(s_sorted.max()+2))\n        self._grp_order=order; self._grp_bounds=bounds\n        self.tr=np.where(~self.is_val)[0]; self.va=np.where(self.is_val)[0]\n        keep = self.s2p[self.six[self.tr]]>=0\n        self.tr = self.tr[keep]\n        print(f\'nbits={self.nbits} pool={len(self.pmass)} train={len(self.tr)} val={len(self.va)}\',flush=True)\n\n    def sample_negs(self, pos_pidx, K, ppm=10.0, rng=None):\n        m=self.pmass[pos_pidx]; tol=m*ppm/1e6\n        lo=np.searchsorted(self.pmass, m-tol,\'left\'); hi=np.searchsorted(self.pmass, m+tol,\'right\')\n        out=np.empty((len(pos_pidx),K), dtype=np.int64)\n        for r,(a,b,p) in enumerate(zip(lo,hi,pos_pidx)):\n            n=b-a\n            if n<=1: out[r]=rng.integers(0,len(self.pmass),K)   # no isomers -> random decoys\n            else:\n                c=rng.integers(a,b,K)\n                bad=(c==p)\n                if bad.any(): c[bad]=np.where(c[bad]+1<b, c[bad]+1, a)\n                out[r]=c\n        return out\n\n    def peers(self, i, rng, kmax=4):\n        """Other spectra of the same structure (for merge augmentation)."""\n        s=self.six[i]\n        a,b=self._grp_bounds[s], self._grp_bounds[s+1]\n        if b-a<=1: return [i]\n        cand=self._grp_order[a:b]\n        k=int(rng.integers(2, min(kmax, b-a)+1))\n        pick=rng.choice(cand, size=min(k,len(cand)), replace=False)\n        if i not in pick: pick=np.concatenate([[i], pick[:-1]])\n        return list(pick)\n\n    def _merged(self, idxs, maxlen):\n        mzs=[]; its=[]\n        for j in idxs:\n            a,b=self.off[j], min(self.off[j]+maxlen, self.off[j+1])\n            mzs.append(self.mz[a:b]); its.append(self.it[a:b])\n        mz=np.concatenate(mzs); it=np.concatenate(its)\n        o=np.argsort(mz); mz,it=mz[o],it[o]\n        keep=np.ones(len(mz),bool)\n        for j in range(1,len(mz)):\n            if mz[j]-mz[j-1] < 0.005:\n                if it[j]>=it[j-1]: keep[j-1]=False\n                else: keep[j]=False\n        mz,it=mz[keep],it[keep]\n        if len(mz)>maxlen:\n            top=np.argsort(-it)[:maxlen]; top.sort(); mz,it=mz[top],it[top]\n        return mz,it\n\n    def batch(self, ids, K=0, rng=None, ppm=10.0, aug=False, merge_p=0.0):\n        B=len(ids); L=MAX_PEAKS   # изм.: fpmodel.MAX_PEAKS\n        lens=np.minimum(self.off[ids+1]-self.off[ids], L); N=max(int(lens.max()),1)\n        mz=np.zeros((B,N),np.float32); it=np.zeros((B,N),np.float32); pad=np.ones((B,N),bool)\n        for r,(i,l) in enumerate(zip(ids,lens)):\n            a=self.off[i]; mz[r,:l]=self.mz[a:a+l]; it[r,:l]=self.it[a:a+l]; pad[r,:l]=False\n        if merge_p>0 and rng is not None:\n            for r,i in enumerate(ids):\n                if rng.random()>=merge_p: continue\n                pk=self.peers(i,rng)\n                if len(pk)<2: continue\n                m2,i2=self._merged(pk, N)\n                n2=len(m2)\n                mz[r,:]=0; it[r,:]=0; pad[r,:]=True\n                mz[r,:n2]=m2; it[r,:n2]=i2; pad[r,:n2]=False\n        if aug and rng is not None:\n            # spectra are noisy measurements; jitter them so the model cannot memorise\n            # exact peak patterns of the 276k training structures (the earlier run\n            # overfit hard: val hardneg-top1 peaked at 0.46 then decayed to 0.13).\n            keep = rng.random((B,N)) > rng.uniform(0.0, 0.30, size=(B,1))   # peak dropout\n            pad = pad | (~keep)\n            it = it * np.exp(rng.normal(0.0, 0.25, size=(B,N))).astype(np.float32)  # intensity jitter\n            mz = mz * (1.0 + rng.normal(0.0, 5e-6, size=(B,N))).astype(np.float32)  # m/z jitter (~5 ppm)\n            allpad = pad.all(1)\n            if allpad.any(): pad[allpad,0]=False\n        d=self.device; T=lambda x: torch.as_tensor(x,device=d)\n        ce=np.where(self.ce[ids]<0,25.0,self.ce[ids]).astype(np.float32)\n        inp=(T(mz),T(it),T(pad),T(self.prec[ids]),T(self.ad[ids]),T(self.ins[ids]),T(ce),T(self.mode[ids]))\n        pos=self.s2p[self.six[ids]]\n        cand=None\n        if K>0:\n            negs=self.sample_negs(pos,K,ppm,rng)\n            cand=np.concatenate([pos[:,None],negs],1)         # (B,K+1), col 0 = positive\n            cand=torch.as_tensor(cand, device=self.PFP.device)\n        ypos=self.PFP[torch.as_tensor(pos, device=self.PFP.device)].to(d).float()\n        return inp, ypos, cand\n\ndef main(argv=None):   # изм.: argv\n    ap=argparse.ArgumentParser()\n    ap.add_argument(\'--steps\',type=int,default=80000); ap.add_argument(\'--bs\',type=int,default=256)\n    ap.add_argument(\'--lr\',type=float,default=3e-4); ap.add_argument(\'--d\',type=int,default=512)\n    ap.add_argument(\'--layers\',type=int,default=6); ap.add_argument(\'--K\',type=int,default=63)\n    ap.add_argument(\'--lam\',type=float,default=1.0); ap.add_argument(\'--warm\',type=int,default=2000)\n    ap.add_argument(\'--out\',default=\'fp_model.pt\'); ap.add_argument(\'--resume\',default=\'\')\n    ap.add_argument(\'--val_every\',type=int,default=2000); ap.add_argument(\'--max_minutes\',type=float,default=1e9)\n    ap.add_argument(\'--seed\',type=int,default=7)\n    ap.add_argument(\'--merge_p\',type=float,default=0.6)\n    ap.add_argument(\'--spec\',default=\'ds/spec.npz\'); ap.add_argument(\'--fpdir\',default=\'up_train\'); ap.add_argument(\'--pooldir\',default=\'.\')\n    ap.add_argument(\'--val_key\',default=\'is_val\')   # изм.: маска контроля из spec.npz\n    a=ap.parse_args(argv)   # изм.: argv\n    wb=Track.from_env(a)   # изм.: W&B — до данных и сидов (их генераторы не трогает)\n    dev=dev_of(); print(\'device\',dev,flush=True)\n    D=Data(a.spec,a.fpdir,a.pooldir,device=dev,val_key=a.val_key)   # изм.: val_key\n    model=FPNet(D.nbits,d=a.d,layers=a.layers).to(dev)   # изм.: fpmodel.FPNet\n    print(\'params %.1fM\'%(sum(p.numel() for p in model.parameters())/1e6),flush=True)\n    torch.manual_seed(a.seed)\n    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01,betas=(0.9,0.98))\n    scaler=torch.amp.GradScaler(\'cuda\') if dev==\'cuda\' else None\n    start=0\n    if a.resume and os.path.exists(a.resume):\n        ck=torch.load(a.resume,map_location=dev); model.load_state_dict(ck[\'model\'])\n        try: opt.load_state_dict(ck[\'opt\'])\n        except Exception: pass\n        start=ck[\'step\']; print(\'resume\',start,flush=True)\n    def lr_at(s):\n        if s<a.warm: return a.lr*s/max(1,a.warm)\n        p=(s-a.warm)/max(1,a.steps-a.warm); return a.lr*(0.02+0.98*0.5*(1+math.cos(math.pi*min(p,1.0))))\n    rng=np.random.default_rng(a.seed)\n    t0=time.time(); rb=rc=racc=0.0; nr=0\n    best_val=-1.0   # keep the checkpoint that generalises best, not the last one\n    def save(step):\n        torch.save({\'model\':model.state_dict(),\'opt\':opt.state_dict(),\'step\':step,\n                    \'nbits\':D.nbits,\'d\':a.d,\'layers\':a.layers}, a.out)\n    for step in range(start,a.steps):\n        for g in opt.param_groups: g[\'lr\']=lr_at(step)\n        ids=rng.choice(D.tr,size=a.bs,replace=False)\n        inp,ypos,cand = D.batch(ids,K=a.K,rng=rng,aug=True,merge_p=a.merge_p)\n        opt.zero_grad(set_to_none=True)\n        ctx = torch.autocast(\'cuda\',dtype=torch.float16) if dev==\'cuda\' else torch.autocast(\'mps\',dtype=torch.float16) if dev==\'mps\' else torch.autocast(\'cpu\',enabled=False)\n        with ctx:\n            z=model(*inp)\n        z=z.float()\n        lb=F.binary_cross_entropy_with_logits(z,ypos)\n        FPc=D.PFP[cand].to(z.device).float()                     # (B,K+1,nbits)\n        raw=torch.bmm(FPc, z.unsqueeze(-1)).squeeze(-1)          # (B,K+1) = f.z  (exact Bayes LL up to const)\n        # centre within the example: subtracting (mean_c f_c).z is a per-example constant,\n        # so the ranking is untouched, but the magnitudes stay small enough for a stable softmax.\n        sc=(raw - raw.mean(dim=1, keepdim=True)) / math.sqrt(D.nbits)\n        tgt=torch.zeros(len(ids),dtype=torch.long,device=z.device)\n        lc=F.cross_entropy(sc,tgt)\n        loss=lb+a.lam*lc\n        if not torch.isfinite(loss):\n            print(f\'  non-finite loss at step {step}; skipping\', flush=True)\n            opt.zero_grad(set_to_none=True); continue\n        if scaler is not None:\n            scaler.scale(loss).backward(); scaler.unscale_(opt)\n            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update()\n        else:\n            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()\n        rb+=lb.item(); rc+=lc.item(); racc+=(sc.argmax(1)==0).float().mean().item(); nr+=1\n        if step%200==0:\n            el=time.time()-t0\n            print(f\'step {step} bce {rb/max(nr,1):.4f} ctr {rc/max(nr,1):.4f} top1 {racc/max(nr,1):.3f} lr {lr_at(step):.2e} {el:.0f}s {(step-start+1)*a.bs/max(el,1):.0f} spec/s\',flush=True)\n            wb.log({\'train/bce\':rb/max(nr,1),\'train/ctr\':rc/max(nr,1),\'train/top1\':racc/max(nr,1),\'train/lr\':lr_at(step),\n                    \'train/elapsed_s\':el,\'train/spec_per_s\':(step-start+1)*a.bs/max(el,1)},step=step)   # изм.: W&B\n            rb=rc=racc=0.0; nr=0\n        if (step+1)%a.val_every==0:\n            model.eval(); vb=[];vacc=[]\n            with torch.no_grad():\n                vids=rng.choice(D.va,size=min(2048,len(D.va)),replace=False)\n                for s in range(0,len(vids),128):\n                    ii=vids[s:s+128]\n                    pos=D.s2p[D.six[ii]]\n                    if (pos<0).any(): ii=ii[pos>=0]\n                    if len(ii)==0: continue\n                    inp,ypos,cand=D.batch(ii,K=a.K,rng=rng,merge_p=a.merge_p)\n                    z=model(*inp).float()\n                    vb.append(F.binary_cross_entropy_with_logits(z,ypos).item())\n                    FPc=D.PFP[cand].to(z.device).float()\n                    raw=torch.bmm(FPc,z.unsqueeze(-1)).squeeze(-1)\n                    sc=(raw-raw.mean(dim=1,keepdim=True))/math.sqrt(D.nbits)\n                    vacc.append((sc.argmax(1)==0).float().mean().item())\n            va=float(np.mean(vacc))\n            print(f\'  VAL step {step} bce {np.mean(vb):.4f} hardneg-top1 {va:.3f}\'\n                  + (\'  <- best\' if va>best_val else \'\'),flush=True)\n            if va>best_val: wb.best=(step+1,va)   # изм.: W&B (шаг чекпойнта, как в save)\n            wb.log({\'val/bce\':float(np.mean(vb)),\'val/hardneg_top1\':va,\'val/best\':int(va>best_val)},\n                   step=step+1)   # изм.: W&B (контроль после step+1 шагов)\n            model.train()\n            if va>best_val:\n                best_val=va; save(step+1)          # only overwrite when validation improves\n        if (time.time()-t0)/60>a.max_minutes:\n            print(\'time budget reached; keeping best-val checkpoint\',flush=True); break\n    print(\'done. best hardneg-top1 = %.3f\'%best_val,flush=True)\n    wb.done(D, model)   # изм.: W&B\n\n\n# ---------------------------------------------------------------------------------------------\n# добавлено (WP8a): файл для инференса\n# ---------------------------------------------------------------------------------------------\nCKPT_KEYS = ("model", "step", "nbits", "d", "layers")\n\n\nclass Track:\n    """W&B-прогон main (casmi.tracking: offline в WANDB_DIR). Без $CASMI_WANDB, без wandb или без casmi/tracking.py\n    (кернел данных встраивает только этот модуль) — пустой; сбой W&B выключает логирование, а не обучение."""\n\n    def __init__(self, project=None, name="", config=None, group="pvfp"):\n        self.run, self.best = None, None\n        if not project:\n            return\n        try:\n            from casmi import tracking\n            self.run = tracking.init(project, name, config or {}, group=group, tags=["pvfp"])\n        except Exception as e:  # noqa: BLE001 — W&B необязателен\n            print(f"W&B выключен: {e!r}", flush=True)\n\n    @classmethod\n    def from_env(cls, a):\n        """Проект $CASMI_WANDB, группа $CASMI_WANDB_GROUP (pvfp), прогон — имя файла --out (fp_merged_ours и т. п.)."""\n        return cls(os.environ.get("CASMI_WANDB"), os.path.splitext(os.path.basename(a.out))[0], dict(vars(a)),\n                   os.environ.get("CASMI_WANDB_GROUP") or "pvfp")\n\n    def _call(self, method, *args, **kw):\n        if self.run is not None:\n            try:\n                getattr(self.run, method)(*args, **kw)\n            except Exception as e:  # noqa: BLE001\n                print(f"W&B {method}: {e!r} — логирование выключено", flush=True)\n                self.run = None\n\n    def log(self, metrics, step=None):\n        self._call("log", metrics, step=step)\n\n    def done(self, D, model):\n        """Итог: лучший hardneg-top1 и шаг его чекпойнта, размеры данных и модели."""\n        s = {"nbits": D.nbits, "pool": len(D.pmass), "train": len(D.tr), "val": len(D.va),\n             "params_m": sum(p.numel() for p in model.parameters()) / 1e6}\n        if self.best is not None:\n            s.update(best_step=self.best[0], best_hardneg_top1=self.best[1])\n        self._call("summary", s)\n        self._call("finish")\n        self.run = None\n\n\n_VAL_RE = re.compile(r"VAL step (\\d+) bce ([-\\d.naif]+) hardneg-top1 ([-\\d.naif]+)([^\\n]*<- best)?")\n\n\ndef val_history(log_text):\n    """Строки «VAL step … bce … hardneg-top1 … [<- best]» лога main → [(шаг, bce, hardneg-top1, лучший)]. Шаг — как\n    в логе; чекпойнт сохраняется при каждой отметке «<- best» с step = шаг + 1, так что файл — последняя отметка\n    (в логе значения округлены до 0.001: при равенстве в логе отметка надёжнее максимума)."""\n    return [(int(s), float(b), float(t), bool(m)) for s, b, t, m in _VAL_RE.findall(log_text)]\n\n\ndef best_from_log(log_text):\n    """Последняя отметка «<- best» (её чекпойнт и сохранён) → (шаг чекпойнта, hardneg-top1) или None."""\n    h = [x for x in val_history(log_text) if x[3]]\n    return (h[-1][0] + 1, h[-1][2]) if h else None\n\n\ndef export_checkpoint(src, dst, **meta):\n    """Чекпойнт обучения (save: model, opt, step, nbits, d, layers) → файл для инференса без состояния оптимизатора.\n    Ключи — как ждёт load_fp_models движка E006 (nbits, d, layers, model); meta — справка (рецепт, лучший hardneg-top1).\n    → сохранённый словарь."""\n    ck = torch.load(src, map_location="cpu", weights_only=False)\n    out = {k: ck[k] for k in CKPT_KEYS}\n    out["model"] = {k: v.detach().cpu().contiguous() for k, v in out["model"].items()}\n    out["meta"] = dict(meta)\n    torch.save(out, dst)\n    return out\n\n\nif __name__ == "__main__":\n    main()\n', 'casmi/tracking.py': '"""Логирование экспериментов в Weights & Biases (необязательно: без wandb или без --wandb — ничего не делает).\n\nНа Kaggle интернет у кернелов обучения обычно выключен, ключа там нет — режим по умолчанию offline: прогон пишется в\nWANDB_DIR (папку вывода кернела), потом локально выгружается командой `wandb sync <папка>/wandb/offline-run-*`.\nОнлайн-режим — WANDB_MODE=online и WANDB_API_KEY в окружении (локальные прогоны после `wandb login`).\n"""\nfrom __future__ import annotations\n\nimport os\nfrom typing import Any\n\n\nclass Run:\n    def __init__(self, run=None):\n        self.run = run\n\n    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:\n        if self.run is not None:\n            self.run.log({k: v for k, v in metrics.items() if isinstance(v, (int, float))}, step=step)\n\n    def summary(self, metrics: dict[str, Any]) -> None:\n        if self.run is not None:\n            for k, v in metrics.items():\n                if isinstance(v, (int, float, str)):\n                    self.run.summary[k] = v\n\n    def finish(self) -> None:\n        if self.run is not None:\n            self.run.finish()\n            self.run = None\n\n\ndef init(project: str | None, name: str, config: dict, group: str | None = None, tags: list[str] | None = None) -> Run:\n    """→ Run (пустой, если project не задан или wandb не установлен)."""\n    if not project:\n        return Run()\n    try:\n        import wandb\n    except ImportError:\n        print("wandb не установлен — логирование выключено", flush=True)\n        return Run()\n    mode = os.environ.get("WANDB_MODE", "offline")\n    run = wandb.init(project=project, name=name, group=group, tags=tags, config=config, mode=mode,\n                     dir=os.environ.get("WANDB_DIR"), reinit=True)\n    return Run(run)\n\n\ndef flatten_ltr(summary: dict) -> dict[str, float]:\n    """Итог ltr.py evaluate (results/<model>.json) → плоские метрики для W&B."""\n    out = {}\n    for s, modes in summary.get("splits", {}).items():\n        for m, r in modes.items():\n            for k in ("mrr", "top1", "in_top25", "n_mol"):\n                if k in r:\n                    out[f"{s}/{m}_{k}"] = r[k]\n    for k, v in summary.get("calib", {}).items():\n        out[f"calib/{k}"] = v\n    vb = summary.get("vs_base")\n    if vb:\n        out.update({"vs_base/delta": vb["delta"], "vs_base/ci_lo": vb["ci"][0], "vs_base/ci_hi": vb["ci"][1],\n                    "vs_base/min_delta": vb["min_delta"]})\n    return out\n'}
JOBS = [{'name': 'fp_single_long_h0', 'args': ['--merge_p', '0.0', '--steps', '92000', '--max_minutes', '660.0', '--val_key', 'is_val_f0'], 'crit': 0.43}, {'name': 'fp_merged_long_h0', 'args': ['--merge_p', '0.6', '--steps', '92000', '--max_minutes', '660.0', '--val_key', 'is_val_f0'], 'crit': 0.47}]
CFG = {'recipe': 'prvsiyan TRAIN_SCRIPT_SRC (analog-propagation-casmi-2026-baseline, Apache-2.0) via casmi.pv_fpmodel', 'tail_every': 60, 'wandb': 'casmi26', 'wandb_group': 'pvfp', 'default_steps': 80000, 'interim': True, 'plan': {'steps': 92000, 'val_every': 2000, 'sec_per_step': 0.4025, 'val_sec': 4.2, 'expected_hours': 10.34, 'max_minutes': 660.0, 'budget_hours': 10.5}, 'min_gpus': 2}

import glob, json, os, subprocess, sys, threading, time

INPUT = os.environ.get("PVFP_INPUT", "/kaggle/input")
WORK = os.environ.get("PVFP_WORKING", "/kaggle/working")
CODE = os.path.join(os.environ.get("PVFP_TMP", "/tmp"), "pvfp_code")
T0 = time.time()
for _rel, _src in SOURCES.items():
    _p = os.path.join(CODE, _rel)
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(_src)
os.makedirs(WORK, exist_ok=True)


def find(name):
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True), key=len)
    assert hits, f"нет {name} во входах"
    return hits[0]


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)

import re
RAW = os.path.join(os.environ.get("PVFP_TMP", "/tmp"), "pvfp_raw")   # чекпойнты с оптимизатором — не в выход
os.makedirs(RAW, exist_ok=True)
sys.path.insert(0, CODE)
import torch
from casmi import pv_fpmodel as pvm

ngpu = torch.cuda.device_count()
log(f"gpu: {[torch.cuda.get_device_name(i) for i in range(ngpu)]} | cpu {os.cpu_count()} | torch {torch.__version__}")
assert ngpu or os.environ.get("PVFP_CPU_OK") == "1", "нет GPU: обучение на CPU не запускаем"
# по карте на модель (CFG.min_gpus; у --long — обе): на одной карте модели идут друг за другом и не укладываются в 12 ч
assert ngpu >= CFG.get("min_gpus", 0) or os.environ.get("PVFP_CPU_OK") == "1", (
    f"GPU {ngpu} < {CFG.get('min_gpus')}: нужен Accelerator GPU T4 ×2 — модели обучаются параллельно, по карте на "
    "модель; на одной карте они пойдут друг за другом и не уложатся в 12 ч сессии Kaggle")
spec = sorted(glob.glob(f"{INPUT}/**/ds/spec.npz", recursive=True), key=len)
assert spec, "нет ds/spec.npz: подключите выход кернела данных (casmi-pvfp-data)"
spec = spec[0]
root = os.path.dirname(os.path.dirname(spec))
ipath = os.path.join(root, "info.json")
info = json.load(open(ipath)) if os.path.exists(ipath) else {}
DATA = {k: info.get(k) for k in ("spectra", "structures", "val_structures", "pool", "nbits", "cap")}   # → meta.data
log(f"данные {root}: {info}")
if CFG.get("plan"):
    log(f"расписание: {CFG['plan']}")
try:   # W&B у процессов обучения (casmi.pv_fpmodel → casmi.tracking): без пакета wandb — логирование выключено
    from importlib.metadata import version as _version
    WANDB_V = _version("wandb")
except Exception:
    WANDB_V = None
WANDB_ENV = {} if not CFG.get("wandb") else dict(
    CASMI_WANDB=CFG["wandb"], CASMI_WANDB_GROUP=CFG.get("wandb_group") or "pvfp", WANDB_DIR=WORK, WANDB_SILENT="true",
    WANDB_MODE=os.environ.get("WANDB_MODE", "offline"))
log(f"W&B: проект {CFG.get('wandb')}, wandb {WANDB_V}, режим {WANDB_ENV.get('WANDB_MODE')}")
init_lock = threading.Lock()
rcs = {}


def run_job(g, job):
    name = job["name"]
    lp, raw = os.path.join(WORK, f"{name}.log"), os.path.join(RAW, f"{name}.pt")
    cmd = [sys.executable, "-m", "casmi.pv_fpmodel", "--spec", spec, "--fpdir", os.path.join(root, "up_train"),
           "--pooldir", root, "--out", raw, *job["args"]]
    env = dict(os.environ, PYTHONPATH=CODE, OMP_NUM_THREADS=str(max(1, (os.cpu_count() or 2) // n)), **WANDB_ENV)
    if ngpu:
        env["CUDA_VISIBLE_DEVICES"] = str(g)
    # загрузка пула: распаковка битов ~10 ГБ ОЗУ на пике — процессы стартуют по очереди (до строки «params»)
    with init_lock:
        log(f"{name} на {'cuda:' + str(g) if ngpu else 'cpu'}: {' '.join(cmd[3:])}")
        with open(lp, "w") as f:
            p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        t = time.time()
        while p.poll() is None and time.time() - t < 1800:
            with open(lp) as f:
                if "params" in f.read():
                    break
            time.sleep(5)
    rcs[name] = p.wait()
    log(f"{name}: код возврата {rcs[name]}")


_isig, _idone = {}, {}


def interim_path(name):
    return os.path.join(WORK, f"interim_{name}.pt")


def interim():
    """Лучший на сейчас чекпойнт модели → файл для инференса в вывод под именем interim_<модель>.pt (meta.interim):
    страховка длинного прогона от обрыва контейнера. Имя не попадает под glob'ы fp_*.pt / fp_*_h<K>.pt — недообученная
    модель не подключится молча, в дело — только переименованием вручную; итоговый экспорт его удаляет. Обучение пишет
    чекпойнт не атомарно — экспорт, только когда (mtime, размер) не изменились за целый тик; файл вывода подменяется
    атомарно (os.replace). Сбой не роняет кернел, повтор — после следующего сохранения."""
    for job in JOBS:
        name = job["name"]
        raw = os.path.join(RAW, f"{name}.pt")
        try:
            st = os.stat(raw)
        except OSError:
            continue
        sig = (st.st_mtime_ns, st.st_size)
        if _isig.get(name) != sig:          # новый или ещё пишется — ждём тик
            _isig[name] = sig
            continue
        if _idone.get(name) == sig:
            continue
        _idone[name] = sig
        tmp = os.path.join(WORK, f".interim_{name}.pt.tmp")
        try:
            ck = pvm.export_checkpoint(raw, tmp, recipe=CFG["recipe"], name=name, args=" ".join(job["args"]),
                                       data=DATA, interim=True)
            os.replace(tmp, interim_path(name))
            log(f"промежуточный interim_{name}.pt: шаг {int(ck['step'])}")
        except Exception as e:  # noqa: BLE001 — страховка не должна ронять обучение
            log(f"промежуточный экспорт {name} не удался: {e!r}")
            if os.path.exists(tmp):
                os.remove(tmp)


n = max(ngpu, 1)
threads = [threading.Thread(target=lambda g=g: [run_job(g, j) for i, j in enumerate(JOBS) if i % n == g])
           for g in range(n)]
for t in threads:
    t.start()
seen = {}


def tail():
    for job in JOBS:
        lp = os.path.join(WORK, f"{job['name']}.log")
        if not os.path.exists(lp):
            continue
        with open(lp) as f:
            lines = f.readlines()
        for line in lines[seen.get(lp, 0):]:
            print(job["name"], line.rstrip(), flush=True)
        seen[lp] = len(lines)


while any(t.is_alive() for t in threads):
    time.sleep(CFG["tail_every"])
    tail()
    if CFG.get("interim"):
        interim()
for t in threads:
    t.join()
tail()


def arg_of(args, key, default):
    """Последнее значение ключа в списке аргументов (как у argparse: позднее перекрывает раннее; сборщик приводит
    --key=value к двум токенам)."""
    v = default
    for a, b in zip(args, args[1:]):
        if a == key:
            v = b
    return v


def schedule(text, steps):
    """Лог модели pv_fpmodel → (пройдено шагов, расписание пройдено целиком, стоп по --max_minutes). Целиком — по
    самому логу: цикл дошёл до «done.» без «time budget reached» (строки «step N» / «VAL step N» идут лишь раз в 200 /
    val_every шагов, по ним конец расписания не кратного им --steps не виден) или строка уже после шага steps - 1
    (стоп по времени на последнем шаге). Иначе пройдено — по последней такой строке (после шага N — N + 1)."""
    budget = "time budget reached" in text
    seen = [int(s) + 1 for s in re.findall(r"(?m)^step (\d+) ", text)]
    seen += [int(s) + 1 for s in re.findall(r"(?m)^\s*VAL step (\d+) ", text)]
    last = max(seen, default=0)
    complete = last >= steps or (bool(re.search(r"(?m)^done\. ", text)) and not budget)
    return (steps if complete else last), complete, budget


summary = {}
for job in JOBS:
    name = job["name"]
    lp, raw, dst = os.path.join(WORK, f"{name}.log"), os.path.join(RAW, f"{name}.pt"), os.path.join(WORK, f"{name}.pt")
    text = open(lp).read() if os.path.exists(lp) else ""
    hist, best = pvm.val_history(text), pvm.best_from_log(text)   # best: (шаг чекпойнта, hardneg-top1)
    rec = dict(rc=rcs.get(name), args=job["args"], criterion=job["crit"], n_val=len(hist),
               best_step=best[0] if best else None, best_hardneg_top1=best[1] if best else None,
               history=[[h[0] + 1, h[2]] for h in hist], file=None)
    steps = int(arg_of(job["args"], "--steps", CFG["default_steps"]))
    done, complete, budget = schedule(text, steps)
    rec.update(steps=steps, steps_done=done, schedule_complete=complete, time_budget_reached=budget)
    if os.path.exists(raw):
        ck = pvm.export_checkpoint(raw, dst, recipe=CFG["recipe"], name=name, args=" ".join(job["args"]),
                                   best_hardneg_top1=rec["best_hardneg_top1"], criterion=job["crit"], data=DATA)
        rec.update(file=os.path.basename(dst), saved_step=int(ck["step"]), size_mb=round(os.path.getsize(dst) / 1e6, 1),
                   has_opt="opt" in torch.load(dst, map_location="cpu", weights_only=False))
        if os.path.exists(interim_path(name)):   # итог записан — страховка больше не нужна
            os.remove(interim_path(name))
    rec["passed"] = bool(best is not None and best[1] >= job["crit"])
    summary[name] = rec
    top = "—" if best is None else f"{best[1]:.3f} (шаг {best[0]})"
    log(f"ИТОГ {name}: hardneg-top1 {top}, критерий ≥ {job['crit']} → {'PASS' if rec['passed'] else 'FAIL'}; "
        f"файл {rec['file']}")
    log(f"РАСПИСАНИЕ {name}: пройдено {done} из {steps} шагов ({'полностью' if complete else 'НЕ полностью'}); "
        f"стоп по --max_minutes: {'да' if budget else 'нет'}")
for p in glob.glob(os.path.join(WORK, ".*.pt.tmp")):   # недописанный промежуточный экспорт
    os.remove(p)
with open(os.path.join(WORK, "pvfp_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
assert all(r == 0 for r in rcs.values()) and len(rcs) == len(JOBS), f"обучение упало: {rcs}"
assert all(s["file"] for s in summary.values()), "нет сохранённого чекпойнта (контроль не прошёл ни разу?)"
