"""Fixed training-only gain table for the meter candidate."""
from scripts.steel_v2 import common as C,alarms as A,meter_fit as M
from models.steel_v2 import meter as B
from scripts import metrics as MM
from pathlib import Path
import numpy as np
OUT=C.OUT/"meter"; DS="gc10"
def run():
 labels,g,fold,attrs,files=A.assembled(DS); k=np.asarray(fold); items={}
 for gain in (0,.5,1,2,4,8,15):
  rows=[None]*len(labels)
  for hold in range(3):
   idx=np.where(k!=hold)[0]
   fit=M.estimate([labels[i] for i in idx],[g["raw"][i] for i in idx],[g["calibrated"][i] for i in idx])
   spec=fit["spec"].copy();spec["gain"]=gain
   for i in np.where(k==hold)[0]:rows[i]=B.change(g["calibrated"][i],spec)
  r=C.record(DS,labels,rows);p=C.point(r)
  items[str(gain)]=dict(all=p["all"],slender=p["slender"],slender_without_dominant=p["residual"],
                         residual_recall=float(p["residual_recall"]),residual_false=p["residual_false"],
                         recall=p["recall"],other=100*MM.group_metrics(r,"other")[0]["weighted_ap"])
 C.save(OUT/"gain_screen.json",dict(training_only=True,description="Three-fold OOF gain comparison, no development frames",
                                    gains=items,files=C.hashes(files)))
 print(items,flush=True)
if __name__=="__main__":C.guard();run()
