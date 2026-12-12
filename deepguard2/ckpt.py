"""Safe reader for the legacy (pre-zip) PyTorch checkpoints of the DFDC models.

Returns the checkpoint with every tensor converted to a NumPy array, without
importing torch. Only the handful of classes these checkpoints actually use
are allowed; anything else raises pickle.UnpicklingError, so a tampered
checkpoint cannot run code (plain torch.load with weights_only=False can).

Why not torch.load? The checkpoints store 'bce_best' as a NumPy scalar. Since
PyTorch 2.6, torch.load defaults to weights_only=True and refuses that object,
so the original app's loader fails on current PyTorch.
"""
import pickle
import struct
import collections
import numpy as np

DTYPES = {
    'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'HalfStorage': np.float16,
    'LongStorage': np.int64, 'IntStorage': np.int32, 'ShortStorage': np.int16,
    'CharStorage': np.int8, 'ByteStorage': np.uint8, 'BoolStorage': np.bool_,
}


_NUMPY_ALLOWED = {('numpy', 'dtype'), ('numpy.core.multiarray', 'scalar'),
                  ('numpy._core.multiarray', 'scalar'), ('_codecs', 'encode')}


class _StorageType:
    def __init__(self, name):
        self.dtype = DTYPES[name]


class _Storage:
    def __init__(self, dtype, numel):
        self.dtype, self.numel, self.data = dtype, numel, None


class _LazyTensor:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)

    def materialize(self):
        base = self.storage.data
        item = base.itemsize
        if len(self.size) == 0:
            return base[self.offset].copy()
        return np.lib.stride_tricks.as_strided(
            base[self.offset:], shape=self.size,
            strides=tuple(s * item for s in self.stride)).copy()


def _rebuild_tensor_v2(storage, storage_offset, size, stride, *args):
    return _LazyTensor(storage, storage_offset, size, stride)


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, storages):
        super().__init__(f)
        self.storages = storages

    def find_class(self, module, name):
        if module == 'torch._utils' and name in ('_rebuild_tensor_v2', '_rebuild_tensor'):
            return _rebuild_tensor_v2
        if module == 'torch' and name in DTYPES:
            return _StorageType(name)
        if module == 'collections' and name == 'OrderedDict':
            return collections.OrderedDict
        if (module, name) in _NUMPY_ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError('checkpoint refers to a class that is not allowed: %s.%s' % (module, name))

    def persistent_load(self, saved_id):
        typename = saved_id[0]
        assert typename == 'storage', saved_id
        _, storage_type, root_key, location, numel, view_metadata = saved_id
        if root_key not in self.storages:
            self.storages[root_key] = _Storage(storage_type.dtype, numel)
        assert view_metadata is None, 'storage views not supported'
        return self.storages[root_key]


def _convert(obj):
    if isinstance(obj, _LazyTensor):
        return obj.materialize()
    if isinstance(obj, dict):
        return obj.__class__((k, _convert(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return type(obj)(_convert(v) for v in obj)
    return obj


def load(path):
    with open(path, 'rb') as f:
        magic = pickle.load(f)
        assert magic == 0x1950a86a20f9469cfc6c, 'not a legacy torch file'
        pickle.load(f)  # protocol version
        pickle.load(f)  # sys info
        storages = {}
        result = _Unpickler(f, storages).load()
        keys = pickle.load(f)
        for key in keys:
            st = storages[key]
            (numel,) = struct.unpack('<q', f.read(8))
            assert numel == st.numel, (key, numel, st.numel)
            nbytes = numel * np.dtype(st.dtype).itemsize
            st.data = np.frombuffer(f.read(nbytes), dtype=st.dtype)
    return _convert(result)
