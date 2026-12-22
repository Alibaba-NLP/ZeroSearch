import unittest

import numpy as np
import torch

from verl.protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto


class DataProtoPaddingTest(unittest.TestCase):
    def test_round_trip_across_world_sizes(self):
        for size, divisor in [(1, 8), (3, 8), (6, 8), (8, 8), (9, 4)]:
            with self.subTest(size=size, divisor=divisor):
                ids = torch.arange(size)
                names = np.array([str(i) for i in range(size)], dtype=object)
                data = DataProto.from_dict(tensors={"ids": ids}, non_tensors={"name": names})
                padded, count = pad_dataproto_to_divisor(data, divisor)
                self.assertEqual(count, (-size) % divisor)
                self.assertEqual(len(padded), size + count)
                expected = torch.arange(size + count) % size
                self.assertTrue(torch.equal(padded.batch["ids"], expected))
                np.testing.assert_array_equal(padded.non_tensor_batch["name"], names[expected.numpy()])
                restored = unpad_dataproto(padded, count)
                self.assertTrue(torch.equal(restored.batch["ids"], ids))
                np.testing.assert_array_equal(restored.non_tensor_batch["name"], names)
