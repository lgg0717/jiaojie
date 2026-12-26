"""Verify source pairing and seed independence, using only saved original validation curves."""
import numpy as np
from statistics import stdev
from scripts.sensitivity.decision import validate_protocol,reference_array,rules,compare
from scripts.sensitivity.joint import DRAW,seed_draws,N_BOOT,range95

def main():
    validate_protocol()
    for role in ("best","last"):
        base=reference_array(role)
        # Triplet vs five, intentionally never reclassify historical candidates.
        got=compare(base[:3],base)
        a=seed_draws(3,1);b=seed_draws(5,0)
        for j,key in enumerate(("slender","all")):
            diff=[]
            for i in range(N_BOOT):
                va=sum(base[s,i+1,j]for s in a[i])/3
                vb=sum(base[s,i+1,j]for s in b[i])/5
                diff.append(va-vb)
            np.testing.assert_allclose(range95(np.array(diff)),got[key]["joint95"],rtol=0,atol=1.e-10)
            assert abs(got[key]["value"]-(base[:3,0,j].mean()-base[:,0,j].mean()))<1.e-11
            assert abs(got[key]["baseline_sd"]-stdev(base[:,0,j]))<1.e-11
        identical=compare(base,base)
        assert all(v["source95"]==[0,0] and v["joint95"][0]<0<v["joint95"][1] for v in identical.values())
    example={"best":{"slender":dict(baseline_sd=1.,value=1.,joint95=[-1.,2.],drop_one=[-9.,0.,2.]),"all":dict(value=0.,joint95=[-.5,.7])}}
    fake=[dict(parameters=1904674,ops=4846336000)]
    assert rules(example,fake)["magnitude_pass"] and not rules(example,fake)["direction_supported"]
    example["best"]["slender"].update(value=.999,joint95=[.2,1.1])
    assert not rules(example,fake)["magnitude_pass"]
    print("Both readouts passed 5000-source x independent 3 vs 5 seed replay, identity and rule boundaries.")

if __name__=="__main__":main()
