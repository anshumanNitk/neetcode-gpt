import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        X = np.array(x)
        G = np.array(gamma)
        B = np.array(beta)
        RM = np.array(running_mean)
        RV = np.array(running_var)

        if training: 
            x_mean=np.mean(X,axis=0)
            var=np.var(X,axis=0)
            x_hat=(X-x_mean)/np.sqrt(var+eps)
            y=G*x_hat+B
            RM=(1-momentum)*RM+momentum*x_mean
            RV=(1-momentum)*RV+momentum*var
        else:
            x_infer_hat=(X-RM)/np.sqrt(RV+eps)
            y=G*x_infer_hat+B
        y=np.round(y,4).tolist()
        RM=np.round(RM,4).tolist()
        RV=np.round(RV,4).tolist()
        return (y,RM,RV)



            




