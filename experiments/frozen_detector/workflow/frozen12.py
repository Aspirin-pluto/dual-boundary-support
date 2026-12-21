"""Final single-image scorer. The localizer is exactly the joint R10 heatmap."""
import numpy as np
def from_top_mean(b,cut_median,ref_residual):
    q1,q3=np.quantile(np.asarray(ref_residual,dtype=np.float64),[.25,.75])
    if q3<=2*q1:
        return b-cut_median
    return b
def score_one(heatmap,cut,ref_residual):
    assert heatmap.shape==(448,448) and cut.shape==(32,32) and np.size(ref_residual)==900
    flat=heatmap.ravel()
    top=np.argpartition(flat,-2007)[-2007:]
    b=float(flat[top].mean())
    return from_top_mean(b,float(np.quantile(cut,.5)),ref_residual)
