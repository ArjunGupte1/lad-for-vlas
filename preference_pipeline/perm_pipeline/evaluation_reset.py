"""Numerical reset checks, separate from saved-input integrity checks."""
import numpy as np

from .rollout_worker import state_hash


class ResetMismatch(ValueError):
    """A runtime reset may be retried in a fresh simulator process."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report or {}


def state_error(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if (actual.ndim != 1 or actual.shape != expected.shape or actual.size < 2
            or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
        return None
    return float(np.max(np.abs(actual - expected)))


def check_initial_state(actual, expected):
    error = state_error(actual, expected)
    if error is None or error > 1e-8:
        raise ResetMismatch('Initial state restoration mismatch',
                            dict(status='initial_mismatch', max_abs_error=error, atol=1e-8))


def check_settled_state(actual, expected_hash, expected=None, *, atol=1e-6, strict=False):
    """Old sets have only a hash: a mismatch cannot quantify numerical drift."""
    actual = np.asarray(actual)
    if actual.ndim != 1 or actual.size < 2 or not np.isfinite(actual).all():
        raise ResetMismatch('Invalid settled state', dict(status='invalid_settled_state'))
    if expected is not None and (state_error(expected, expected) is None or state_hash(expected) != expected_hash):
        raise ValueError('Saved settled state checksum mismatch')
    actual_hash = state_hash(actual)
    report = dict(expected_hash=expected_hash, actual_hash=actual_hash,
                  reference_available=expected is not None, max_abs_error=None, atol=atol)
    if expected is not None:
        error = state_error(actual, expected)
        report['max_abs_error'] = error
        if error is None or error > atol:
            raise ResetMismatch('Settled state exceeds numerical tolerance', dict(report, status='settled_mismatch'))
    if strict and actual_hash != expected_hash:
        raise ResetMismatch('Settled state checksum differs in strict mode', dict(report, status='strict_hash_mismatch'))
    report['status'] = ('hash_match' if actual_hash == expected_hash else
                        'within_tolerance' if expected is not None else 'legacy_hash_mismatch')
    return report
