"""Inspect specific public abstract records. Store a catalog with identifiers, not source text."""
from scripts.u1_review.literature import OUT,HOST,write,url,get,clean,tags
import sys,hashlib,json,re
from datetime import datetime,timezone
GROUPS={
    'protocol':'''10.1117/1.JEI.31.4.043001
10.1117/12.2305330
10.1109/ainit70033.2026.11558047
10.1109/cvidl70130.2026.11637634
10.1109/cscwd68734.2026.11582549
10.1088/1361-6501/ae26a5
10.1109/icctit68197.2025.11406547
10.1109/icsip70099.2026.11744331
10.1109/access.2026.3750197
10.1109/csis-iac63491.2024.10919284
10.1109/jiot.2026.3699312
10.1109/access.2025.3599978
10.1088/2631-8695/ae7d90
10.1088/2631-8695/aebc45''',
    'localization':'''10.1109/access.2025.3650430
10.1007/s10489-021-02540-x
10.1109/cvpr.2019.00300
10.1109/iccv51070.2023.00353
10.1109/cvprw50498.2020.00171
10.1016/j.neucom.2016.09.045
10.1016/j.neunet.2021.03.024
10.1109/ccdc58219.2023.10327141
10.1109/ijcnn52387.2021.9534289
10.1109/iros58592.2024.10802847
10.1109/tgrs.2026.3653106
10.1088/1742-6596/2770/1/012026
10.1088/1361-6501/ae9976
10.1088/1361-6501/ae8bce
10.1038/s41598-026-60355-7
10.1038/s41598-025-29751-3'''
}
def inspect(name,what,limit):
    ds=GROUPS[name].strip().lower().splitlines()
    path=HOST["oa"]+"?"+url.urlencode(dict(filter='doi:'+'|'.join(ds),per_page=40,
        select='id,title,publication_date,doi,authorships,primary_location,abstract_inverted_index,type'))
    raw=get(path)
    src=json.loads(raw)
    out={};obj={}
    for d in src['results']:
        k=d['doi'].split("doi.org/")[-1].lower()
        assert k in ds
        a=d.get('abstract_inverted_index') or {}
        words=clean(" ".join(j for _,j in sorted((ix,w) for w,l in a.items() for ix in l)))
        obj[k]=words
        out[k]=dict(id=d['id'],title=clean(d['title']),year=d['publication_date'],type=d['type'],
            authors=[v['author']['display_name'] for v in d['authorships']],abstract=bool(a),
            venue=(((d.get('primary_location') or {}).get('source') or {}).get('display_name')),
            flags=tags(words),source_url='https://doi.org/'+k)
    file=OUT/'abstract_metadata'/(name+'.json')
    if not file.exists():
        write(file,json.dumps(dict(request=path,access_utc=datetime.now(timezone.utc).isoformat(),
            response_sha256=hashlib.sha256(raw).hexdigest(),results=out,missing=sorted(set(ds)-out.keys())),
            ensure_ascii=False,indent=1).encode())
    for i,k in enumerate(ds):
        if k not in out:print(i,k,'not in response');continue
        z=out[k];print(i,z['id'].split('/')[-1],z['year'],z['title'][:52],len(obj[k]))
        if str(i) in what or 'all' in what:print(obj[k][:limit])
if __name__=='__main__':inspect(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
