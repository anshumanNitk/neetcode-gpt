import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        # Normalize x, then scale by gamma
        # Return result rounded to 4 decimal places as a list
        X=np.array(x)
        G=np.array(gamma)
        x_square=np.mean(X**2)
        rms=np.sqrt(x_square+eps)
        x_norm=X/rms
        x_final=G*x_norm
        answer=np.round(x_final,4).tolist()
        return answer


