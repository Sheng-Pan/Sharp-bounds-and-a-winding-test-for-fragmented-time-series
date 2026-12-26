"""Verify the four rational certificates without SciPy or an LP solver."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json


def verify(cert):
    k,j,e=cert['k'],cert['j'],cert['ell']
    alphabet=range(k)
    words=list(product(alphabet,repeat=j+1))
    short=list(product(alphabet,repeat=e))
    nodes=list(product(alphabet,repeat=j))
    mu=dict(zip(short,map(F,cert['mu'])))
    centres=cert['centre_first_last']
    coords=cert['coords']
    event=[int(sum((coords[i]-c)**2 for i,c in zip((w[0],w[-1]),centres))
               <=cert['radius']**2) for w in words]
    def codes(seq):
        return {w:i for i,w in enumerate(seq)}
    short_idx,node_idx=codes(short),codes(nodes)
    marginal=[sum(p for w,p in mu.items() if w[0]==a) for a in alphabet]
    for name in ('frechet','relaxed','stationary','neg_lower'):
        block=cert[name]
        x={int(i):F(v) for i,v in block['x'].items()}
        y=Counter({int(i):F(v) for i,v in block['y'].items()})
        assert all(0<=i<len(words) and v>=0 for i,v in x.items()) and sum(x.values())==1
        if name=='frechet':
            rhs=marginal*2
        elif name=='relaxed':
            rhs=list(mu.values())*(j+2-e)
        else:
            rhs=list(mu.values())+[F(0)]*len(nodes)
        assert all(0<=i<len(rhs) for i in y)
        observed=Counter()
        primal=F(0)
        for index,(w,h) in enumerate(zip(words,event)):
            if name=='frechet':
                terms=[(w[0],1),(k+w[-1],1)]
            elif name=='relaxed':
                terms=[(t*len(short)+short_idx[w[t:t+e]],1) for t in range(j+2-e)]
            else:
                terms=[(short_idx[w[:e]],1),(len(short)+node_idx[w[:-1]],1),
                       (len(short)+node_idx[w[1:]],-1)]
            reward=-h if name=='neg_lower' else h
            assert sum(a*y[i] for i,a in terms)>=reward
            mass=x.get(index,F(0))
            for i,a in terms:
                observed[i]+=mass*a
            primal+=mass*reward
        assert all(observed[i]==v for i,v in enumerate(rhs))
        assert primal==sum(y[i]*v for i,v in enumerate(rhs))==F(block['value'])
    mark=F(0)
    for w,h in zip(words,event):
        p=mu[w[:e]]
        for t in range(1,j+2-e):
            if not p:break
            prefix=w[t:t+e-1]
            p*=mu[w[t:t+e]]/sum(mu[prefix+(a,)] for a in alphabet)
        mark+=h*p
    assert mark==F(cert['markov'])
    relaxed={words[int(i)]:F(v) for i,v in cert['relaxed']['x'].items()}
    for node in nodes:
        left=sum(v for w,v in relaxed.items() if w[:-1]==node)
        right=sum(v for w,v in relaxed.items() if w[1:]==node)
        if left!=right:
            print('Relaxed witness at node',node,'prefix',left,'suffix',right)
            break
    print('All exact rational checks passed;',len(words),'disc constraints per certificate.')


if __name__=='__main__':
    verify(json.loads(Path(__file__).with_name('disc_certificate.json').read_text(encoding='utf-8-sig')))
