import json, collections, itertools
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog('rdApp.*')

def key14(m):
    try: return MolToInchiKey(m)[:14]
    except Exception: return None

def heavy_no_dummy(q):
    rw=Chem.RWMol(q)
    for i in sorted((a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum()==0),reverse=True):
        rw.RemoveAtom(i)
    return rw.GetMol().GetNumAtoms()

recs=[json.loads(l) for l in open('artifacts/np_holdout/np_holdout_records_BASELINE.jsonl')]
d4=[r for r in recs if r['tier']=='D4']
pool=pd.read_parquet('artifacts/v3_clean/candidate_union.parquet',columns=['inchikey14','molecular_formula','canonical_smiles'])
by_form=collections.defaultdict(list); sk={}
for ik,f,s in zip(pool['inchikey14'].astype(str),pool['molecular_formula'].astype(str),pool['canonical_smiles'].astype(str)):
    by_form[f].append((ik,s)); sk[ik]=s

rec=0; n=0
for r in d4[:30]:
    k,f=r['key14'],r.get('formula')
    seeds=[(ik,s) for ik,s in by_form.get(f,[]) if ik!=k]
    tm=Chem.MolFromSmiles(sk[k])
    if tm is None: continue
    tkey=key14(tm); theavy=tm.GetNumHeavyAtoms(); tmass=Descriptors.MolWt(tm)
    vocab={}
    for _,s in seeds:
        m=Chem.MolFromSmiles(s)
        if m is None: continue
        for fr in set(BRICS.BRICSDecompose(m,returnMols=False)):
            q=Chem.MolFromSmiles(fr)
            if q is not None: vocab.setdefault(fr,q)
    tfrags=set(BRICS.BRICSDecompose(tm,returnMols=False))
    tv=[f2 for f2 in tfrags if f2 in vocab]
    if not tv: continue
    n+=1
    # require ALL truth fragments present in vocab
    if len(tv)<len(tfrags): 
        print('  %s incomplete vocab (%d/%d)'%(k,len(tv),len(tfrags))); continue
    # try all ways to link every attachment site of the truth fragment set
    sites=collections.defaultdict(list)
    for fr in tv:
        q=vocab[fr]
        sites[fr]=[a.GetIdx() for a in q.GetAtoms() if a.GetAtomicNum()==0]
    nsite=sum(len(v) for v in sites.values())
    # correct closed-shell assembly needs exactly 2 free attachment sites total
    ok=False; tried=0
    frl=list(tv)
    if nsite==2:
        perm=list(itertools.permutations(range(len(frl))))
        for pm in perm:
            comb=Chem.RWMol(Chem.CombineMols(vocab[frl[pm[0]]],vocab[frl[pm[1]]]))
            off=vocab[frl[pm[0]]].GetNumAtoms()
            d0=sites[frl[pm[0]]]; d1=[off+x for x in sites[frl[pm[1]]]]
            n0=[x.GetIdx() for x in comb.GetAtomWithIdx(d0[0]).GetNeighbors()]
            n1=[x.GetIdx() for x in comb.GetAtomWithIdx(d1[0]).GetNeighbors()]
            comb.AddBond(n0[0],n1[0],Chem.BondType.SINGLE)
            for i in sorted((d0[0],d1[0]),reverse=True): comb.RemoveAtom(i)
            m=comb.GetMol()
            try:
                Chem.SanitizeMol(m)
            except Exception: continue
            tried+=1
            if m.GetNumHeavyAtoms()==theavy and abs(Descriptors.MolWt(m)-tmass)<0.5 and key14(m)==tkey:
                ok=True; break
    rec+=int(ok)
    print('  %s truthfrags=%d sites=%d tried=%d recon=%s'%(k,len(tv),nsite,tried,ok))
print('\nreconstructed %d/%d = %.3f'%(rec,n,rec/max(n,1)))