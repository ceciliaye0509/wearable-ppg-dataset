"""Read one trusted participant NPZ a window at a time with bounded memory."""
from contextlib import ExitStack
from pathlib import Path
import zipfile
import numpy as np

BIG=('ppg_grid_timestamp_ms','ppg_rawslot_values','ppg_rawslot_mask',
     'ppg_rawslot_timestamp_ms','ppg_resampled_values','ppg_resampled_mask',
     'ppg_baseline_retained_mask','ppg_model_retained_mask')
STATIC={'participant','devices','channels','target_fs','window_sec','stride_sec','config_json'}

def iter_windows(path):
    """Yield independent window dictionaries; only read trusted NPZ files.

    Full iteration verifies the ZIP CRC for each streamed large field. The
    variable-length ECG arrays use NumPy pickle and must come from a trusted
    source. Check the release SHA-256 before use.
    """
    path=Path(path)
    with ExitStack() as stack:
        archive=stack.enter_context(np.load(path,allow_pickle=True))
        count=len(archive['source_window_index'])
        small={k:archive[k] for k in archive.files if k not in BIG}
        z=stack.enter_context(zipfile.ZipFile(path));streams={}
        for key in BIG:
            f=stack.enter_context(z.open(key+'.npy'));version=np.lib.format.read_magic(f)
            reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
            shape,fortran,dtype=reader(f)
            if not shape or shape[0]!=count or fortran or dtype.hasobject:raise ValueError('Invalid streamed array: '+key)
            rowshape=shape[1:];size=int(np.prod(rowshape,dtype=np.int64))*dtype.itemsize
            streams[key]=(f,rowshape,dtype,size)
        for i in range(count):
            row={k:(v if k in STATIC else v[i]) for k,v in small.items()}
            for key,(f,shape,dtype,size) in streams.items():
                data=f.read(size)
                if len(data)!=size:raise ValueError('Truncated field '+key)
                row[key]=np.frombuffer(data,dtype=dtype).reshape(shape)
            yield row
        for key,(f,_,_,_) in streams.items():
            if f.read(1):raise ValueError('Unexpected trailing bytes in '+key)
