"""Post-submission audit. Count neural trainings, analytic fits, reused detectors and failed partial logs separately."""
import argparse,hashlib,io,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/"reports"
RUNS=ROOT/"runs"
OUT=REPORT/"stability"
PREVIOUS=REPORT/"transverse/inventory.json"
STAGES=("edgegrad","normal","consensus","removal","fitted","binstrip","gaps","extent","complement","apron","flexure","deficit","envelope","linefield","exposure","longreplay","firstmoment","dualaxis")
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    out=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):out.update(chunk)
    return out.hexdigest()


def summarize(stages):
    old=read(PREVIOUS)
    rows=[];seen={};skips=[]
    for path in stages:
        stage=REPORT/path
        study=stage/"study_lock.json"
        if not study.exists():
            skips.append(path)
            continue
        order=read(study)["order"]
        lock=sha(study)
        known=read(stage/"results.json") if (stage/"results.json").is_file() else {}
        if known:assert known["lock"]==lock
        hashes={r["name"]:r["audit"] for r in known.get("trials",[])}
        for n in order:
            root=RUNS/n
            check=root/(path+"_audit.json")
            if not check.exists():
                assert n not in hashes
                if root.exists():skips.append(n)
                continue
            if known:assert hashes[n]==sha(check)
            a=read(check)
            r=read(root/"record.json")
            z=read(root/"validation/metrics.json")
            assert r["status"]=="completed" and a["name"]==n and a["lock"]==lock
            assert r["best_sha256"]==z["sha256"]==sha(root/"weights/best.pt")
            for f in ["record.json","validation/metrics.json","validation/predictions.json.gz","weights/best.pt"]:
                assert a["files"][f"runs/{n}/{f}"]==sha(root/f)
            ds=r["spec"]["dataset"]
            objective=n.split("_")[2]
            seed=int(r["spec"]["seed"])
            assert z["name"]==n and n.split("_")[1]==ds and n.endswith(f"_s{seed}")
            base=read(RUNS/f"{ds}_r0_s{seed}"/"validation/metrics.json")
            def values(v):return [100*v["groups"][group][k] for group,k in (("slender","weighted_ap"),("all","macro_ap"))]
            u,v=values(z);left,right=values(base)
            if path=="extent":
                kind="analytic"
                assert a["epochs"]==0 and a["analytic_fits"]==1 and r["analytic_fits"]==1
                assert not (root/"weights/last.pt").exists()
                seen[a["source"]]=a["read_s"]
                extra=a["stage_s"];neural=0.;batches=0
            else:
                kind="neural"
                assert r["epochs"]==a["epochs"]==60 and a["batches"]==60*dict(neu=81,gc10=115)[ds]
                assert r["last_sha256"]==sha(root/"weights/last.pt")
                log=list(csv.DictReader((root/"results.csv").open(encoding="utf-8-sig")))
                assert len(log)==60 and float(log[-1]["time"])==a["train_csv_s"]
                assert len(list((root/"coverage").glob("transfer*.npz")))==60
                extra=0.;neural=a["train_csv_s"];batches=a["batches"]
            rows.append(dict(name=n,stage=path,kind=kind,dataset=ds,variant=objective,seed=seed,start=r["started"],
                parent=a.get("source",a.get("parent","")),epochs=a["epochs"],batches=batches,
                best_epoch=a.get("best_epoch",""),seconds=neural,analytic_stage_s=extra,
                parameters=a["parameters"],ops=a["ops"],budget=a["budget"],frames=a["frames"],predictions=a["predictions"],
                slender=u,all=v,slender_delta_pp=u-left,all_delta_pp=v-right,best=r["best_sha256"],audit=sha(check),lock=lock))
    rows.sort(key=lambda x:x["start"])
    assert len(set(r["name"] for r in rows))==len(rows)
    prior=old["totals"]
    updates=dict(training=sum(r["kind"]=="neural" for r in rows),epochs=sum(r["epochs"] for r in rows),
        train_batches=sum(r["batches"] for r in rows),train_log_hours=sum(r["seconds"] for r in rows)/3600,
        frames=sum(r["frames"] for r in rows),predictions=sum(r["predictions"] for r in rows))
    total={k:prior[k]+n for k,n in updates.items()}
    interrupted=[]
    # Existing in-place partials stay in their original folders. Only mark documented, inactive runs.
    partials=sorted(set(RUNS.glob("interrupted_cp*")) | set(RUNS.glob("interrupted_gp_*")) | set(RUNS.glob("interrupted_df_*")) | set(RUNS.glob("interrupted_en_*")) | set(RUNS.glob("interrupted_lf_*")) | set(RUNS.glob("interrupted_fx_*")) | set(RUNS.glob("interrupted_bd_*")) | set(RUNS.glob("interrupted_xp_*")) | set(RUNS.glob("interrupted_lr_*")) | set(RUNS.glob("interrupted_fm_*")))
    if "cm_gc10_cross_s43" in skips and (REPORT/"complement/算力决策.md").exists():
        stopped=RUNS/"cm_gc10_cross_s43"
        assert not (stopped/"validation/metrics.json").exists()
        assert len(list((stopped/"coverage").glob("transfer*.npz")))==43
        assert len(list(csv.DictReader((stopped/"results.csv").open(encoding="utf-8-sig"))))==43
        partials.append(stopped)
        skips.remove(stopped.name)
    for folder in partials:
        for doc in folder.glob("**/results.csv"):
            logs=list(csv.DictReader(doc.open(encoding="utf-8-sig")))
            interrupted.append(dict(path=doc.relative_to(ROOT).as_posix(),epochs=len(logs),time=float(logs[-1]["time"]),hash=sha(doc)))
    info=dict(previous=prior,prior_hash=sha(PREVIOUS),neural_and_all_evaluations=updates,total=total,
        new_analytic_fits=sum(r["kind"]=="analytic" for r in rows),extra_cpu_read_s=sum(seen.values()),
        excluded_partial_logs=interrupted,excluded_open_or_unstarted=skips,reviewed_trials=len(rows))
    return rows,info


def run(mode):
    rows,info=summarize(STAGES)
    print(json.dumps(info,ensure_ascii=False))
    if mode=="preview":return
    OUT.mkdir(exist_ok=True,parents=True)
    stream=io.StringIO()
    writer=csv.DictWriter(stream,list(rows[0]),lineterminator="\n")
    writer.writeheader();writer.writerows(rows)
    for title,text in (("post_submission.csv",stream.getvalue()),("post_submission.json",json.dumps(info,ensure_ascii=False,indent=2)+"\n")):
        target=OUT/title
        if mode=="verify":assert target.read_bytes()==text.encode("utf-8")
        else:
            with target.open("xb") as f:f.write(text.encode("utf-8"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("preview","write","verify"))
    run(parser.parse_args().mode)
