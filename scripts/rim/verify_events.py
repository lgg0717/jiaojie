"""No additional losses. Reconstruct native feature transfer and arithmetic epoch readout."""
from models.repay.mean import check_mean
from scripts.repay.verify_events import ordinary
import numpy as np


def inspect(path,epoch,arm,record,files):
    f=path/f"coverage/transfer{epoch:03d}.npz"
    with np.load(f,allow_pickle=False)as z:
        result=ordinary(z,"full")
        result.update(check_mean(z))
    assert result["batches"]==record["batches"]
    files.append(f)
    return result
