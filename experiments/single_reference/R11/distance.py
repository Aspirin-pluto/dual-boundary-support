"""Identical input tokens for the official PCA and NN controls. One reference at a time."""
from pathlib import Path as P
import numpy as np,sys,torch
sys.path.insert(0,str(P(__file__).parent/'src'))
from subspacead.core.pca import PCAModel
from subspacead.post_process.scoring import calculate_anomaly_scores
cache=P(sys.argv[1])/'large/cache'
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
def unit(x):
    return torch.nn.functional.normalize(torch.from_numpy(x).to('cuda'),dim=-1)
Q=np.load(cache/'test.npy').reshape(64,1024,1024)
u=unit(Q)
xy=torch.arange(1024,device='cuda')
far=torch.maximum((xy[:,None]//32-xy//32).abs(),(xy[:,None]%32-xy%32).abs())>2
for t in range(5):
    S=np.load(cache/f'{t}.npy').reshape(31,1024,1024)
    bank=unit(S).flatten(0,1)
    model=PCAModel(ev=.99)
    basis=model.fit(lambda:iter(S),1024,31744,31)
    p=calculate_anomaly_scores(Q.reshape(-1,1024),basis,'reconstruction').reshape(64,32,32)
    # Cosine distance to the 31-view bank and to each unrotated normal patch.
    near=torch.cat([(1-x@bank.T).amin(1) for x in u]).view(64,32,32)
    ref=bank[:1024]
    loo=(1-ref@ref.T).masked_fill(~far,float('inf')).min(1).values
    radius=torch.quantile(loo,.95).clamp(min=1e-7)
    dist=(1-u@ref.T).clamp(min=0)
    # quantized distances are used only for the new support test
    np.savez(cache/f'aux{t}.npz',pca=p,nn=near.cpu().numpy(),radius=radius.item(),dist=dist.half().cpu().numpy())
    print(t,basis['k'],radius.item(),flush=True)
