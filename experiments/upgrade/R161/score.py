"""Primary decisions. All entries in a row are product-group averages, lower is better."""
import numpy as np
METHODS=('Zero','Offset','Half','Pool','Average','Safe','Shuffle')
def endpoints(loss):
    # [reference, target query, exterior query, arm, location].
    assert loss.shape==(5,4,4,len(METHODS),1024) and np.isfinite(loss).all() and loss.min()>=0
    assert np.array_equal(loss[:,:,:,0],np.broadcast_to(loss[:,:,:1,0],loss[:,:,:,0].shape))
    hard=np.argsort(-loss[:,:,:1,:1],kind='stable',axis=-1)[...,:11]
    vals={'mean':loss.mean(-1,dtype='f8'),
          'tail':np.partition(loss,-11,axis=-1)[...,-11:].mean(-1,dtype='f8'),
          'fixed':np.take_along_axis(loss,hard,axis=-1).mean(-1,dtype='f8')}
    d=np.eye(4,dtype=bool)
    return {k:{'true':v[:,d].mean(1),'swap':v[:,~d].mean(1)} for k,v in vals.items()}

def gate(rows):
    assert len(rows)==9 and len(set(d['product'] for d in rows))==9
    def diff(a,b):
        return np.mean([r[a]-r[b] for r in rows]).item()
    wins=sum(int(r['Safe']<r['Offset']) for r in rows)
    checks={'better_than_swap':diff('Safe','Safe_swap')<0,
            'better_than_zero':diff('Safe','Zero')<0,
            'better_than_offset':diff('Safe','Offset')<0,
            'five_or_more_wins':wins>=5,
            'tail_not_worse':diff('Safe_tail','Offset_tail')<=0}
    return dict(wins=wins,checks=checks,passed=all(checks.values()))
