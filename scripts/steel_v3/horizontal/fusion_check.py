"""Post hoc isolation of the history vs common-path discrepancy. No model selection."""
from .evaluate import (C, B, OUT, LOCK, T, A, H, R, S, F, Path, torch, np,
                       setup, read, archive, weight, net_at, seeds, measure, path, DATASETS)


@torch.inference_mode()
def diagnose(d, role, s):
    ref = archive(d,role,"D3",s)
    common = read(d,role,"D3",s)
    w = weight(d,role,"D3",s)
    assert C.sha(w) == ref["student_sha256"] == common["student_sha256"]
    models = {device:net_at(w,d,"D3",device).to("cuda:0") for device in ("cpu","cuda:0")}
    head = T.restore(d,None,s,"gain")
    frames = ref["frames"]
    outputs = {device:[] for device in models}
    for start in range(0,len(frames),8):
        x = A.V.tensor([A.get(d,f["name"]) for f in frames[start:start+8]],d,"cuda:0")
        for device,model in models.items():
            y = head(model(x)[0],x)
            assert y.isfinite().all()
            outputs[device].extend(H.nms(y))
    rows = []
    for device,boxes in outputs.items():
        result = S.from_rows(ref,boxes,"fusion_diagnostic","D3",C.sha(w))
        score = measure(result)
        match = lambda r: sum(np.array_equal(x,y) for x,y in zip(S.as_rows(r),S.as_rows(result),strict=True))
        row = dict(ds=d,role=role,seed=s,fuse=device,n=len(frames),equal_archive=match(ref),
                   equal_common=match(common),slender=score["slender"],all=score["all"])
        rows.append(row)
        print(row,flush=True)
    return rows


def main():
    folder = OUT/"fusion_check.json"
    if folder.exists():
        C.check(C.load(folder)["files"])
        print("PASS | fusion diagnostic")
        return
    deps = [LOCK,Path(__file__),Path(__file__).with_name("evaluate.py"),Path(F.__file__)]
    rows = []
    for d in DATASETS:
        setup(d)
        for role in R.ROLES:
            deps.append(B.HIST/d/(role+".json"))
            for s in seeds(d,"D3"):
                rows.extend(diagnose(d,role,s))
                deps.append(path(d,role,"D3",s).with_suffix(".check"))
    assert len(rows) == 24
    table = OUT/"fusion_check.csv"
    B.save_csv(table,rows)
    C.save(folder,dict(comparisons=len(rows),post_hoc=True,files=C.hashes([*deps,table])))


if __name__ == "__main__":
    main()
