from panel import *
def chroma(path):
 a=cv2.resize(cv2.imread(str(path)),(448,448),interpolation=cv2.INTER_AREA).astype('f')
 v=a-a.mean(-1,keepdims=True)
 x=v.reshape(32,14,32,14,3)
 p=x.mean((1,3));var=np.maximum(0,(x*x).mean((1,3))-p*p).mean(-1)
 H=(9*cv2.blur(p,(3,3),borderType=cv2.BORDER_REPLICATE)-p)/8
 innovation=((p-H)**2).mean(-1)
 return np.stack([var,innovation])
def process(c):
 n=len(jobs()[c][2])
 key='source' if c in json.load(open('source/selection.json')) else 'external'
 f=json.load(open(key+'/selection.json'))[c]
 chrom=np.stack([chroma(Path(key,k[1],k[2])) for k in f[:n]])
 save('color/'+c+'_cross.npz',v=chrom)
 V,I=chrom.transpose(1,0,2,3)
 print(c,*np.round([(I/(I+V+.01)).mean(),(I>V+.01).mean(),np.median(I**.5),np.median(V**.5),np.mean(np.minimum(1.,np.sqrt(I/(V+1)))),np.mean(I)/(.1+np.mean(V))],3),flush=True)
if __name__=='__main__':
 for c in sys.argv[1:]:process(c)
