from transformer import base_transformer as tf


class Pipeline(tf):
    def __init__(self, steps):
        super().__init__()
        if not steps:
            raise ValueError("No content available")
        for elements in steps:
            if not isinstance(elements, tf):
                raise TypeError("Error")
        self._steps = list(steps)

    def fit(self, x):
        self._is_fitted = True
        current = x
        for element in self._steps:
            current = element.fit_transform(current)
        return self

    def transform(self, x):
        self._check_is_fitted()
        current = x
        for element in self._steps:
            current = element.transform(current)
        return current

    def fit_transform(self, x):
        self._is_fitted = True
        current = x
        for step in self._steps:
            current = step.fit_transform(current)
        return current

    def __len__(self):
        return len(self._steps)

    def __getitem__(self, index):
        return self._steps[index]

    def __call__(self, x):
        return self.transform(x)

    def __repr__(self):
        name = [s.__class__.__name__ for s in self._steps]
        return f"Pipeline (steps = {name})"
