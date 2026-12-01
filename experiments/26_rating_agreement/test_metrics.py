from itertools import combinations

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from metrics import agreement


def test_perfect_and_undefined():
    x = np.tile(np.arange(1, 6)[:, None], (1, 4))
    assert all(v == 1 for v in agreement(x).values())
    for data in (np.ones((8, 4)), np.empty((0, 4))):
        assert all(np.isnan(v) for v in agreement(data).values())


def test_independent():
    x = np.random.default_rng(26).integers(1, 6, (20000, 4))
    assert all(abs(v) < 0.02 for v in agreement(x).values())


def test_systematic_bias():
    x = np.array([[1, 1, 4], [1, 2, 4], [2, 2, 5], [2, 2, 5]])
    result = agreement(x)
    # Independent reference: enumerate all subject pairs for each distinct rater pair.
    for field, loss in [('conger', lambda a,b: a != b),
                        ('conger_linear', lambda a,b: abs(a-b)),
                        ('conger_quadratic', lambda a,b: (a-b)**2)]:
        obs, exp = [], []
        for j,k in combinations(range(3), 2):
            obs.extend(loss(x[:,j], x[:,k]))
            exp.extend(loss(x[:,j,None], x[None,:,k]).ravel())
        assert result[field] == pytest.approx(1 - np.mean(obs)/np.mean(exp))
    assert result['alpha_nominal'] != pytest.approx(result['conger'])
    assert result['conger'] != pytest.approx(np.mean([
        cohen_kappa_score(x[:,j], x[:,k]) for j,k in combinations(range(3), 2)]))


@pytest.mark.parametrize('weights,key', [(None,'conger'), ('linear','conger_linear'),
                                         ('quadratic','conger_quadratic')])
def test_two_raters(weights, key):
    x = np.array([[1,1],[1,4],[4,5],[4,4],[5,1],[5,4],[1,5]])
    ref = cohen_kappa_score(*x.T, labels=[1,2,3,4,5], weights=weights)
    assert agreement(x)[key] == pytest.approx(ref)


def test_disagreement_components():
    from metrics import disagreement_components
    x = np.array([[1, 1, 2], [4, 5, 4], [5, 2, 4]])
    components = disagreement_components(x)
    pooled_pairs = list(combinations(x.ravel(), 2))
    for name, (do, de, coefficient) in components.items():
        assert 1 - do / de == pytest.approx(coefficient)
        if name.startswith('alpha_'):
            expected = [a != b if name == 'alpha_nominal' else (a-b)**2
                        for a, b in pooled_pairs]
            assert de == pytest.approx(np.mean(expected))
