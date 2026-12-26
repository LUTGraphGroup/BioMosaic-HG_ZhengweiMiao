"""Validate model inputs by entity ID, row order, edge ranges and version. No training."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
EXT = ROOT / 'extensions' / 'BioKG_PathwayUpdated' / 'data' / 'BioKG'
BASE = ROOT / 'data' / 'BioKG'
DIMS = dict(drug=512, disease=768, gene=1280, phenotype=768, pathway=768)

def require(test, message):
    if not test:
        raise ValueError(message)

def verify():
    all_rows = []
    saved = {}
    for name in ('OpenBioLink', 'PrimeKG', 'BioKG', 'BioKG_PathwayUpdated'):
        folder = EXT if name.endswith('Updated') else ROOT / 'data' / name
        med = 'pathway' if name.startswith('BioKG') else 'phenotype'
        counts, edges = {}, {}
        for key in ('drug','disease','gene',med):
            path = folder / (key + '_to_idx.json')
            mapping = json.loads(path.read_text(encoding='utf-8-sig'))
            n = counts[key] = len(mapping)
            require(sorted(map(int,mapping.values())) == list(range(n)), str(path))
            expected = sorted(mapping, key=lambda k: int(mapping[k]))
            path = folder / (key + '_features.npz')
            with np.load(path, allow_pickle=False) as feat:
                x = feat['vectors']
                mask = feat['observed_mask']
                require(x.shape == (n,DIMS[key]) and np.isfinite(x).all(), str(path))
                require(mask.shape == (n,) and np.isin(mask,[0,1]).all(),str(path))
                require(np.array_equal(feat['row_idx'],np.arange(n)),str(path))
                require(feat['entity_id'].astype(str).tolist() == expected,str(path))
                all_rows.append([name, key, n, DIMS[key], int(mask.sum()), int(n-mask.sum())])
        pairs = ['drug-disease','drug-gene','disease-gene','drug-'+med,'disease-'+med]
        if med == 'pathway':
            pairs.append('gene-pathway')
        for pair in pairs:
            a,b = pair.split('-')
            path = folder / (pair+'.csv')
            seen = edges[pair] = set()
            with path.open(encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):
                    i,j = int(row[a+'_idx']), int(row[b+'_idx'])
                    require(0 <= i < counts[a] and 0 <= j < counts[b],str(path))
                    require((i,j) not in seen, 'duplicate pair in '+str(path))
                    seen.add((i,j))
            require(len(seen)>0,str(path))
        print(name, {k:len(v) for k,v in edges.items()})
        saved[name] = edges
    for k,v in saved['BioKG'].items():
        new = saved['BioKG_PathwayUpdated'][k]
        require((v <= new if k.endswith('pathway') else v == new),k)
    for key in ('drug','disease','gene','pathway'):
        fn = key+'_features.npz'
        with np.load(BASE/fn,allow_pickle=False) as a, np.load(EXT/fn,allow_pickle=False) as b:
            for field in ('entity_id','vectors','observed_mask'):
                require(np.array_equal(a[field],b[field][:len(a[field])]),fn+' '+field)
    print('Input checks passed.')
    return all_rows, saved

if __name__ == '__main__':
    verify()
