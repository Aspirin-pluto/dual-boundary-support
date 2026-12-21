"""The one mechanism check. Use an identical brightness-conditioned reference and window sizes.
Remove the local offset and scale inferred from the exterior only, in both calibration and scoring."""
from region import *
def null(d,m):return joint(d,m,context=False)
def baseline(X,_):return fit_joint(X,False)
if __name__=='__main__':
    for c in sys.argv[1:]:build(c,'no_ring',calc=baseline,describe=colours,make=null)
