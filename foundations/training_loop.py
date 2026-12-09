import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        # X: (n_samples, n_features)
        # y: (n_samples,) targets
        # epochs: number of training iterations
        # lr: learning rate
        #
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        # Initialize w = zeros, b = 0
        # return (np.round(w, 5), round(b, 5))
        n_samples=X.shape[0]
        n_features=X.shape[1]
        b=np.array([0])
        w=np.zeros((n_features,1))
        y_code=y.reshape(-1,1)

        for i in range(epochs): 
            y_hat=X@w+b
            loss=np.mean((y_hat-y_code)**2)
            dw=(2/n_samples)*X.T@ (y_hat-y_code)
            db=2*np.mean(y_hat-y_code)
            w=w-lr*dw
            b=b-lr*db
        
        w_final=np.round(w.flatten(),5)
        b_final=np.round(float(b.item()),5)

        return (w_final,b_final)



        
