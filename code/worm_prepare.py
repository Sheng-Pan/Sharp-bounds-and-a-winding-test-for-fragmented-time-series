"""Rebuild the eight posture extracts from public feature files and archived camera metadata."""
from pathlib import Path
import hashlib
import json
import requests
import io
from functools import lru_cache
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import shutil
import h5py
import numpy as np

USER_AGENT = {"User-Agent": "JRSSB-loop-test-replication/1.0"}

HERE = Path(__file__).resolve().parents[1]/'results'/'worm_natural_windows'

def extract(record, feature_path):
    source = json.loads((HERE / 'sources.json').read_text())[record]
    raw_path = HERE / 'camera_metadata' / (record + '-metadata.npz')
    assert hashlib.md5(feature_path.read_bytes()).hexdigest() == source['feature_md5']
    with np.load(raw_path) as m, h5py.File(feature_path) as h:
        assert field_hash(m) == source['camera_fields_sha256']
        ds = h['features_timeseries']
        t = ds['timestamp'].astype(int)
        raw = m['timestamp_raw']
        assert np.array_equal(t, np.arange(raw[-1] + 1)) and np.all(np.diff(raw) > 0)
        x = ds['eigen_projection_2'].astype(float)
        y = ds['eigen_projection_3'].astype(float)
        acquired = np.zeros(t.size, bool)
        acquired[raw] = True
        stage = np.zeros(t.size, bool)
        pos = m['stage_position_pix']
        stage_times = m['stage_log']['stage_time']
        edges = np.diff(np.r_[True, np.isfinite(pos).all(1), True].astype(int))
        for lo, hi in zip(np.flatnonzero(edges == -1), np.flatnonzero(edges == 1)):
            if lo == 0 or hi == len(pos) or np.all(pos[lo - 1] == pos[hi]):
                continue
            start, end = m['timestamp_time'][[lo - 1, hi]]
            if np.any((stage_times >= start - 1) & (stage_times <= end + 1)):
                stage[raw[lo:hi]] = True
        usable = acquired & (ds['skeleton_id'] >= 0)
        x[~usable] = np.nan
        y[~usable] = np.nan
        step = round(.2 * float(ds.attrs['fps']))
        valid = np.isfinite(x[::step])
        windows = np.lib.stride_tricks.sliding_window_view(valid, 4)
        other = windows[:, :3].all(1) & ~windows[:, 3] & acquired[::step][3:] & ~stage[::step][3:]
        skeleton = ds['skeleton_id'][::step][3:]
        reasons = dict(no_skeleton=int((other & (skeleton < 0)).sum()),
                       missing_mode_with_id=int((other & (skeleton >= 0)).sum()))
        return reasons, dict(x=x, y=y, stage=stage, absent=~acquired, fps=float(ds.attrs['fps']))

def field_hash(arr):
    h = hashlib.sha256()
    for key in sorted(arr):
        value = np.ascontiguousarray(arr[key])
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()


class CameraRanges(io.RawIOBase):
    """Seekable 64 KiB ranges for the four metadata arrays in a large camera file."""

    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0
        self.session = requests.Session()
        self.session.headers.update(USER_AGENT)
        retries = Retry(total=4, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
        self.session.mount('https://', HTTPAdapter(max_retries=retries))
        self.block = lru_cache(maxsize=128)(self.fetch)

    def fetch(self, start):
        end = min(start + 65536, self.size) - 1
        with self.session.get(self.url, params={'download': 1, 'block': start},
                              headers={'Range': f'bytes={start}-{end}'},
                              stream=True, timeout=60) as response:
            response.raise_for_status()
            if response.headers.get('Content-Range') != f'bytes {start}-{end}/{self.size}':
                raise OSError('camera server did not return the requested byte range')
            return response.content

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), max(0, self.size - self.position))
        written = 0
        while written < count:
            start = self.position // 65536 * 65536
            offset = self.position - start
            part = self.block(start)[offset:offset + count - written]
            if not part:
                raise OSError('short camera range')
            buffer[written:written + len(part)] = part
            self.position += len(part)
            written += len(part)
        return written

    def close(self):
        self.block.cache_clear()
        self.session.close()
        super().close()


def download_inputs(record, cache):
    feature = cache / (record + '.h5')
    camera = HERE / 'camera_metadata' / (record + '-metadata.npz')
    if feature.exists() and camera.exists():
        return feature
    response = requests.get('https://zenodo.org/api/records/' + record, headers=USER_AGENT, timeout=60)
    response.raise_for_status()
    files = response.json()['files']
    if not feature.exists():
        entry = next(f for f in files if f['key'].endswith('_features.hdf5'))
        pending = feature.with_suffix('.part')
        with requests.get(entry['links']['self'], headers=USER_AGENT, stream=True, timeout=120) as response:
            response.raise_for_status()
            with pending.open('wb') as out:
                shutil.copyfileobj(response.raw, out)
        if hashlib.md5(pending.read_bytes()).hexdigest() != entry['checksum'].split(':')[1]:
            raise ValueError('feature checksum mismatch for ' + record)
        pending.replace(feature)
    if not camera.exists():
        entry = next(f for f in files if f['key'].endswith('.hdf5') and 'features' not in f['key'])
        camera.parent.mkdir(exist_ok=True)
        url = 'https://zenodo.org/records/' + record + '/files/' + requests.utils.quote(entry['key'])
        with CameraRanges(url, entry['size']) as remote, h5py.File(remote) as h:
            keys = ('stage_position_pix', 'stage_log', 'timestamp/raw', 'timestamp/time',
                    'stage_movement/is_stage_move', 'stage_movement/stage_vec')
            fields = {k.replace('/', '_'): h[k][()] for k in keys if k in h}
        expected = json.loads((HERE/'sources.json').read_text())[record]['camera_fields_sha256']
        if field_hash(fields) != expected:
            raise ValueError('camera field checksum mismatch for ' + record)
        np.savez_compressed(camera, **fields)
    return feature


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path, help='cache for public feature HDF5 downloads')
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    reasons = {}
    for record in json.loads((HERE / 'sources.json').read_text()):
        feature = download_inputs(record, args.cache)
        reasons[record], values = extract(record, feature)
        output = HERE / (record + '.npz')
        if output.exists():
            with np.load(output) as old:
                assert all(np.array_equal(v, old[k], equal_nan=True) for k, v in values.items())
        else:
            np.savez_compressed(output, **values)
    (HERE/'fourth_frame_flags.json').write_text(json.dumps(reasons, indent=2) + '\n')
