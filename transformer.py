import numpy as np
from abc import ABC, abstractmethod


class not_fit_error(RuntimeError):
    pass


class base_transformer():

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
        return self.fit(x), self.transform(x)
