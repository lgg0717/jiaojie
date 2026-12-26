"""Recompute official TP matrices and independent frozen-protocol curves after postprocessing."""
from types import SimpleNamespace
import numpy as np
from scripts.contour.source import torch,identity,summarize
from scripts.bootstrap import bootstrap_counts,paired_curves
from scripts.sensitivity import decision,joint
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou,ap_per_class


def metric_record(origin, outputs, model_id, name):
    """Recompute overlaps and AP from detections only. Never copy prior matches or scores."""
    iouv = torch.tensor(origin["iou_thresholds"],dtype=torch.float32)
    native = SimpleNamespace(iouv=iouv)
    frames,correct,detectors,truths = [],[],[],[]
    for f,rows in zip(origin["frames"],outputs,strict=True):
        rows = np.ascontiguousarray(rows,dtype=np.float32)
        assert rows.ndim==2 and rows.shape[1]==6 and len(rows)<=300
        assert np.isfinite(rows).all() and np.all(np.diff(rows[:,4])<=0.)
        assert np.all((rows[:,4]>.001)&(rows[:,4]<=1.)) and np.all(rows[:,2:4]>rows[:,:2])
        assert np.all(rows[:,5]==rows[:,5].astype(int)) and np.all((rows[:,5]>=0)&(rows[:,5]<len(origin["names"])))
        # Same native CPU matcher and FP32 IoU routine used at validation.
        det = torch.from_numpy(rows)
        truth = torch.tensor(f["truth"],dtype=torch.float32).view(-1,4)
        target = torch.tensor(f["targets"],dtype=torch.float32).view(-1,5)[:,0]
        ious = box_iou(truth,det[:,:4])
        tp = DetectionValidator.match_predictions(native,det[:,5],target,ious)
        correct.append(tp.numpy())
        detectors.append(rows)
        truths.append(target.numpy())
        frames.append(dict(f,classes=rows[:,5].astype(int).tolist(),scores=rows[:,4].tolist(),
                           boxes=rows[:,:4].tolist(),ious=ious.tolist()))
    all_rows = np.concatenate(detectors)
    ap = ap_per_class(np.concatenate(correct),all_rows[:,4],all_rows[:,5],np.concatenate(truths),
                      plot=False,names=dict(enumerate(origin["names"])))[5]
    r = dict(origin,frames=frames,native_ap=ap.tolist(),sha256=model_id,name=name,
             student_sha256=origin["sha256"],tal_source="frozen detector upstream of refinement")
    assert identity(r)==identity(origin)
    summary = summarize(r)
    assert summary["max_native_ap_error"]<1e-7
    return r,summary


def curves(record, summary):
    """The base and candidate use the identical ordered image sources."""
    ref = joint.anchor(record["dataset"])[0]
    assert identity(ref)==identity(record) and record["iou_thresholds"]==ref["iou_thresholds"]
    counts = bootstrap_counts(ref)
    a = []
    absent = {}
    for key in joint.KEYS:
        values,absent[key] = paired_curves(record,key,counts)
        item = 100*values[key]
        metric="macro_ap" if key=="all" else "weighted_ap"
        assert abs(item[0]-100*summary["groups"][key][metric])<1e-8
        a.append(item)
    out = np.stack(a,-1)
    assert out.shape==(5001,2)
    return out,absent


def decision_neu(records,budget):
    decision.validate_protocol()
    result = {role:joint.compare(records[role],decision.reference_array(role)) for role in joint.ROLES}
    return dict(results=result,**decision.rules(result,budget))
