import numpy as np
import numpy.typing as npt

arr32 = npt.NDArray[np.float32]


def get_nrmse(pred_trajectory: arr32, true_trajectory: arr32) -> float:
    rmse = np.sqrt(((true_trajectory - pred_trajectory) ** 2.0).mean())
    std = true_trajectory.std()

    return rmse / std if std != 0 else np.inf

def get_mape(
    pred_trajectory: arr32, true_trajectory: arr32, eps: float = 1e-4
) -> float:
    mask = true_trajectory > eps
    mape = np.abs(
        np.divide(
            pred_trajectory - true_trajectory,
            true_trajectory,
            out=np.zeros_like(pred_trajectory),
            where=mask,
        )
    )
    mask = mask.astype(np.float32) / mask.mean(dtype=np.float32)
    return (mape * mask).mean() * 100
