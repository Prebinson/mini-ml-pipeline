import numpy as np
from abc import ABC, abstractmethod


class not_fit_error(RuntimeError):
    pass


class base_transformer(ABC):

    total_created = 0

    def __init__(self):
        self._is_fitted = False
        base_transformer.total_created += 1

    @property
    def is_fitted(self):
        return self._is_fitted

    @staticmethod
    def checking_input(x):
        check_input = np.asarray(x, dtype=float)
        if check_input.ndim != 2 or check_input.size == 0:
            raise ValueError
        return check_input

    def _check_is_fitted(self):
        if not self._is_fitted:
            raise not_fit_error(f"{self.__class__.__name__} is not fitted")

    @abstractmethod
    def fit(self, x):
        pass

    @abstractmethod
    def transform(self, x):
        pass

    def fit_transform(self, x):
        return self.fit(x).transform(x)
class standard_scaler(base_transformer):
    def __init__(self):
        super().__init__()
        self._mean=None
        self._std=None
    @property
    def mean_(self):
        return self._mean

    @property
    def std_(self):
        return self._std

    def fit(self, x):
        X = self.checking_input(x)
        self._mean = X.mean(axis=0)
        self._std = X.std(axis=0)
        self._is_fitted = True
        return self
    def transform(self,X):
        self._check_is_fitted()
        self.checking_input(X)
        safe_std = np.where(self._std==0,1.0,self._std)
        return (X - self._mean)/safe_std


class min_max_scaler(base_transformer):
    def __init__(self,low=0.0,high=1.0):
        super().__init__()
        if low>=high:
            raise ValueError("Low must be less than high")
        self._low=low
        self._high=high
        self._min=None
        self._max=None
    @property
    def low(self):
        return self._low
    @property
    def high(self):
        return self._high
    @property
    def min_(self):
        return self._min
    @property
    def max_(self):
        return self._max
    def fit(self,x):
        X=self.checking_input(x)
        self._min = X.min(axis=0)
        self._max = X.max(axis=0)
        self._is_fitted = True
        return self
    def transform(self,x):
        self._check_is_fitted()
        X=self.checking_input(x)
        data_range = self._max-self._min
        safe_range = np.where(data_range==0,1.0,data_range)
        return ((X - self._min)/ safe_range)*(self.high - self.low)+self.low
class value_clipper(base_transformer):
        def __init__(self, min_value=0.0, max_value=10.0):
            super().__init__()
            if min_value>=max_value:
                raise ValueError("Minimum value should be less then maxiimum value")
            self._min_value=min_value
            self._max_value=max_value
        @property
        def min_value(self):
            return self._min_value
        @property
        def max_value(self):
            return self._max_value
        def fit(self,x):
            self.checking_input(x)
            self._is_fitted = True
            return self
        def transform(self,x):
            self._check_is_fitted()
            X = self.checking_input(x)
            clipped = np.clip(X,self._min_value,self._max_value)
            return clipped

            
            





    

    
