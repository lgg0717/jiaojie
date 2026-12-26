"""Independent class-table reconstruction of the reported endpoints, including macro vs. weighted checks."""
from scripts.steel_v2 import common as C
from pathlib import Path
import csv,io,statistics
OUT=C.ROOT/"reports/steel_unified"
def write(name,table):
    p=OUT/(name+".csv")
    data=io.StringIO(newline="")
    wr=csv.DictWriter(data,fieldnames=list(table[0]))
    wr.writeheader();wr.writerows(table)
    raw=data.getvalue().encode("utf-8-sig")
    if not p.exists():
        with p.open('xb') as f:f.write(raw)
    assert p.read_bytes()==raw
    return p
def validate(a,z):
    assert abs(a-z)<1e-8,(a,z)
def reconstruct(item,names):
    table=item["mean"]["groups"]
    def point(q,name):
        k=q[name]["classes"]
        r=[(c,k[c]["n"],k[c]["ap"]) for c in names if k[c]["n"]>0]
        assert sum(m for c,m,v in r)==q[name]["n"]
        def weighted(parts):
            return sum(n*ap for _,n,ap in parts)/sum(n for _,n,_ in parts)
        avg=statistics.mean(v for _,_,v in r)
        keep=[e for e in r if e[0]!=names[-1]]
        return avg,weighted(r),weighted(keep),statistics.mean(v for _,_,v in keep)
    def scores(q):
        a,b,c,e=point(q,"all")
        _,x,y,_=point(q,"slender")
        validate(a,q["all"]["macro_ap"]);validate(b,q["all"]["weighted_ap"])
        validate(x,q["slender"]["weighted_ap"]);validate(y,q["slender"]["without_dominant"])
        return dict(all=a,slender=x,slender_without_dominant=y,all_without_dominant=e,other=point(q,"other")[1])
    avg=scores(table)
    for i,j in enumerate(item["individual"]):
        solo=scores(j["groups"])
        for key,x in solo.items():validate(100*x,item["scores"][key][i])
    for key,val in avg.items():validate(val,statistics.mean(item["scores"][key]))
    return avg
def run():
    classes=[];arms=[];op=[];proof={};files=[]
    dep=OUT/"deploy/decision.json"
    mode=C.load(dep)["chosen"]
    files.append(dep)
    for d,names in C.NAMES.items():
        proof[d]={}
        for role in ("best","last"):
            p=OUT/d/(role+".json")
            base=C.OUT/"study/flat"/d/(role+".json")
            z=C.load(p);a=C.load(base)
            C.check(z["files"])
            files.extend([base,p])
            items={k:a["readouts"][k] for k in ("r0","student","v1","joint")}
            items.update(z["readouts"])
            if role=="best":
                ctrl=OUT/d/"controls.json"
                q=OUT/"deploy"/d/"summary.json"
                files.extend([ctrl,q])
                for key,v in C.load(ctrl)["outcomes"].items():items[key]=v["readout"]
                items[mode]=C.load(q)["modes"][mode]["results"]
            for k,r in items.items():
                v=reconstruct(r,names)
                arms.append(dict(dataset=d,role=role,arm=k,batch=1 if k==mode else 8,
                                 seeds=len(r["individual"]),**v))
                for g in ("all","slender","other"):
                    for c in names:
                        x=r["mean"]["groups"][g]["classes"][c]
                        classes.append(dict(dataset=d,role=role,arm=k,group=g,label=c,n=x["n"],AP50_95=x["ap"]))
                for name,y in r["mean"]["operating"].items():
                    op.append(dict(dataset=d,role=role,arm=k,metric=name,threshold=.25,
                              **{f:y[f] for f in ("truth","tp","fp","recall","precision","fp_per_image")},
                              recall_at_025_fpi=y["recall_at_fpi"]["0.25"]))
            tests=z["comparisons"]["r0"]
            for key,m in tests.items():
                validate(m["value"],m["candidate"]-m["reference"])
                validate(m["candidate"],statistics.mean(items["unified"]["scores"][key]))
                validate(m["reference"],statistics.mean(items["r0"]["scores"][key]))
            eligible=tests["slender"]["candidate"]>=tests["slender"]["reference"]+statistics.stdev(tests["slender"]["reference_scores"])
            eligible &= tests["slender"]["joint95"][0]>0 and tests["all"]["value"]>=0 and min(z["worst"]["reduction"])>=25
            if d=="gc10":eligible &= all(z["comparisons"][k]["slender_without_dominant"]["value"]>0 for k in ("r0","v1"))
            assert bool(eligible)==z["decision"]["accepted"]
            proof[d][role]=dict(means_from_class_AP=True,passed=bool(eligible),arms=len(items),
                slender_threshold=tests["slender"]["reference"]+statistics.stdev(tests["slender"]["reference_scores"]))
    files.extend([write("class_AP",classes),write("arm_AP",arms),write("operating",op),Path(__file__)])
    C.save(OUT/"audit.json",dict(files=C.hashes(files),checks=proof,backend=mode))
    print("macro, component weights, seed arrays and decisions verified",proof)
if __name__=="__main__":C.guard();run()
