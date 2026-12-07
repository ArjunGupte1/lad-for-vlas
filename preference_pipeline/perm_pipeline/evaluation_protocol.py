"""Plain byte-array IPC, compatible across the model/simulator NumPy versions."""
import numpy as np


def pack(array):
    array = np.ascontiguousarray(array)
    if array.dtype.hasobject:
        raise ValueError('Object arrays are not supported')
    return {'shape': array.shape, 'dtype': str(array.dtype), 'data': array.tobytes()}


def unpack(packet):
    dtype = np.dtype(packet['dtype'])
    if dtype.hasobject:
        raise ValueError('Object arrays are not supported')
    return np.frombuffer(packet['data'], dtype=dtype).reshape(packet['shape']).copy()
