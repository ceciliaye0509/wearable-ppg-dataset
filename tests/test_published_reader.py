import tempfile
import unittest
from pathlib import Path
import numpy as np
from hrv.common.dataset import iter_rows
from hrv.common.streaming_reader import BIG

class PublishedReaderTest(unittest.TestCase):
    def test_streams_published_rows_and_static_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'release_P1.npz'
            fields = {key: np.arange(6, dtype=np.float32).reshape(2, 3) for key in BIG}
            fields.update(source_window_index=np.array([11, 12]), participant=np.array('P1'),
                          devices=np.array(['Earring', 'Ring', 'Watch']), channels=np.array(['green', 'ir']))
            np.savez_compressed(p, **fields)
            rows = list(iter_rows(directory))
            self.assertEqual([int(r['source_window_index']) for r in rows], [11, 12])
            self.assertEqual(str(rows[0]['participant']), 'P1')
            self.assertEqual(rows[1]['devices'].tolist(), ['Earring', 'Ring', 'Watch'])
            np.testing.assert_array_equal(rows[1][BIG[0]], [3, 4, 5])

if __name__ == '__main__':
    unittest.main()
