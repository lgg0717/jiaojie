"""Generate the self-contained local evidence viewer from signed, completed reports."""
from pathlib import Path
from statistics import median
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
DEST = REPORTS / "contour_delivery"
SOURCE = Path(__file__).with_name("dashboard.html")
DATA = {"neu": "contour", "gc10": "contour_gc"}
ROLES = ("best", "last")
METRICS = ("slender", "all")
ARMS = ("off", "transposed", "blind", "move", "quality", "short", "long", "candidate", "clip", "vote")
FINGERPRINTS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def note(path):
    assert path.resolve().is_relative_to(ROOT)
    FINGERPRINTS[path.relative_to(ROOT).as_posix()] = sha(path)


def load(name):
    path = REPORTS / (name + ".json")
    note(path)
    return json.loads(path.read_text("utf8"))


def same(a,b,tol=1e-7):
    assert abs(a-b)<tol,(a,b)


def gap(item):
    return [item["value"], *item["joint95"]]


def formal(ds):
    name = DATA[ds]
    dec = load(name + "/main/decision")
    gate = load(name + "/decision")
    assert dec["dataset"] == ds and dec["replicates"] == 5000 and dec["seeds"] == [42,43,44]
    assert dec["study"] == gate["study"] == sha(REPORTS / name / "study_lock.json")
    note(REPORTS / name / "study_lock.json")
    for key, value in gate["signatures"].items():
        p=REPORTS/name/key/"decision.json"
        assert sha(p) == value
        note(p)
    assert len(gate["signatures"])==11
    b = load(name + "/main/budget")
    before = b["42"]["reference"]
    after = [max(x["total"][i] for x in b.values()) for i in (0,1)]
    reductions = [100*(1-x/y) for x,y in zip(after,before,strict=True)]
    if ds=="neu":
        for a,x in zip(reductions,dec["cost_reduction"],strict=True): same(a,x)
    else:
        assert sha(REPORTS/name/"main/budget.json")==dec["budget"]
        assert sha(REPORTS/name/"main/secondary.json")==dec["secondary"]
        for i in range(2): same(reductions[i],min(x["reduction"][i] for x in b.values()))
        assert dec["criteria"]["reductions"]==(min(reductions)>=25)
    groups = load(name + "/main/secondary")
    controls = load(name + "/controls")
    compare = "contour_compare/"+ds+"/"
    full = load(compare + "compact_minus_full")["results"]
    spans = load("contour_compare/rules/"+ds+"_flat/results")["comparisons"]
    audit = load("contour_compare/"+ds+"_source_audit")
    gallery = load("contour_delivery/"+ds+"_gallery")
    assert gallery["sha256"] == sha(ROOT/gallery["output"])
    note(ROOT/gallery["output"])
    result = dict(folder=name, gate=gate["status"], before=before, after=after, reductions=reductions,
                  images=audit["val_count"], overlap=audit["shared"]["source"]["shared_val_images"],
                  lock=dec["study"], gallery="../../"+gallery["output"],roles={})
    for role in ROLES:
        main = dec["results"][role]
        effects = load(compare+"effects_"+role)
        components = load(compare+"components_"+role)
        assert components["max_abs_error_pp"] < 1e-7
        baseline = groups[role]["baseline"]
        cand = groups[role]["candidate"]
        primary = {}
        for key in METRICS:
            z=main[key]
            co=components["results"][key]
            s=co["by_iou"]
            assert len(s["base"])==len(s["main"])==10
            same(sum(s["base"])/10,z["baseline_mean"])
            same(sum(s["main"])/10,z["mean"])
            same(sum(co["class_contributions"].values()),z["value"])
            same(co["total"],z["value"])
            assert z["valid_draws"] == 5000
            cls=[]
            for k,a in baseline[key]["classes"].items():
                q=cand[key]["classes"][k]
                w=co["class_contributions"][k]
                assert a["n"]==q["n"]
                n=a["n"]
                if n:
                    same(w,(q["ap"]-a["ap"])*(n/baseline[key]["n"] if key=="slender" else 1/len(cand[key]["classes"])))
                else: same(w,0)
                cls.append([k,n,a["ap"],q["ap"],w])
            d=effects["contrasts"]["main_minus_base"][key+"_without_dominant"]
            tests={arm:gap(controls[arm][role][key]) for arm in ARMS}
            for arm in ("span70","template"):
                tests[arm]=gap(spans[arm][role]["main_minus_rule"][key])
            tests["r0_main"]=gap(full[role][key])
            for arm in ARMS: same(z["mean"],controls[arm][role][key]["mean"])
            primary[key]=dict(n=cand[key]["n"],ref=z["baseline_mean"],measured=z["mean"],sd=z["sd"],
                dispersion=z["baseline_sd"],scores=z["scores"],diff=gap(z),traces=s,classes=cls,
                drop=gap(d),nDrop=cand[key]["n"]-cand[key]["classes"][co["dominant"]]["n"],
                noMain=[d["reference"],d["candidate"]],dominant=co["dominant"],tests=tests,
                deletion=[min(z["drop_one"]+z["baseline_drop_one"]),max(z["drop_one"]+z["baseline_drop_one"])],
                contribution={k:q["mean"] for k,q in co["position_and_score"].items()})
        result["roles"][role]=dict(metrics=primary,
            aux={k:[baseline[k]["n"],baseline[k]["weighted_ap"],cand[k]["weighted_ap"]]
                 for k in ("other","horizontal","vertical","unseen_slender") if k in baseline})
    return result


def extra(ds, result):
    comp="contour_compare/"
    a=load(comp+"constant/"+ds+"/summary")["comparisons"]
    factor=load("contour_factor/"+ds+"/summary")
    for role,row in result["roles"].items():
        op=load(comp+"operating/"+ds+"/"+role)
        for k,p in row["metrics"].items():
            for variant in ("constant","anonymous","interior"):
                p["tests"][variant]=gap(a["main_minus_"+variant][role][k])
            p["operating"]={}
            for j in ("50","75"):
                p["operating"][j]={}
                for label,x in op["groups"].items():
                    estimates=x[k+"_"+j]
                    p["operating"][j][label]=[estimates[t]["mean"] for t in
                        ("precision","recall","fp_per_frame","recall_without_dominant")]
            p["factor"]={}
            for cell in ("dense","dense_span","compact","compact_span"):
                stats=factor["summary"]
                v=stats[cell+"_off"][role][k]["value"]
                w=stats[cell+"_main"][role][k]["value"]
                diff=gap(factor["comparisons"][cell+"_main_minus_"+cell+"_off"][role][k])
                same(w-v,diff[0])
                p["factor"][cell]=[v,w,diff]
            same(p["factor"]["compact_span"][1],p["measured"])
        row["threshold"]=op["estimated"]
    study=load("contour_nested/"+ds+"/results")
    assert study["training_only"] and not study["independent_seed_estimate"]
    result["nested"]={}
    for k in ("slender","all","slender_without_dominant","all_without_dominant"):
        m=study["comparisons"]["main_minus_teacher"][k]
        x=study["pooled"]["teacher"]["score"][k]
        y=study["pooled"]["main"]["score"][k]
        same(y-x,m["delta"])
        result["nested"][k]=[x,y,[m["delta"],*m["source95"]]]
    result["latency"]={}
    for device in ("cpu","cuda"):
        jobs=[load(f"contour_delivery/latency/{ds}_s{s}_{device}") for s in (42,43,44)]
        assert all(j["same_output"] and j["batch"]==1 and len(j["measurements"])==144 for j in jobs)
        for suf in (("","_graph") if device=="cuda" else ("",)):
            result["latency"][device+suf]={m:[median(j["summary_ms"][m+suf][v] for j in jobs)
                      for v in ("median","p95")] for m in ("r0","off","main","fast","r0_calibrated")}
    return result


def render(mode):
    assert mode in ("preview","build","verify")
    data={}
    for ds in DATA:
        if mode=="preview" and not (REPORTS/DATA[ds]/"decision.json").exists(): continue
        entry=formal(ds)
        if mode!="preview": extra(ds,entry)
        data[ds]=entry
    if mode!="preview":
        assert set(data)==set(DATA)
        archive=load("contour_delivery/portable")
        assert sha(ROOT/archive["archive"])==archive["sha256"]
        note(ROOT/archive["archive"])
    note(SOURCE)
    note(Path(__file__))
    raw=SOURCE.read_text("utf8")
    assert raw.count("__REPORT__")==1
    encoded=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    html=raw.replace("__REPORT__",encoded).encode("utf8")
    path=DEST/("preview.html" if mode=="preview" else "index.html")
    if mode=="preview":
        path.write_bytes(html)
        print(path,len(html))
        return
    if mode=="build" and not path.is_file():
        with path.open("xb") as stream: stream.write(html)
    assert path.read_bytes()==html
    proof=DEST/"dashboard.json"
    manifest=dict(html=sha(path),inputs=FINGERPRINTS)
    if mode=="build" and not proof.is_file():
        with proof.open("x",encoding="utf8") as stream:
            json.dump(manifest,stream,ensure_ascii=False,sort_keys=True,indent=2)
    assert json.loads(proof.read_text("utf8"))==manifest
    print(path,len(html),sha(path),len(FINGERPRINTS))


if __name__=="__main__":
    assert __debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT
    render(sys.argv[1])
