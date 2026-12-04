import unittest

from train_hover import should_record_episode


class TrainHoverRecordingTests(unittest.TestCase):
    def test_records_only_each_configured_episode(self):
        self.assertFalse(should_record_episode(49, 50))
        self.assertTrue(should_record_episode(50, 50))
        self.assertFalse(should_record_episode(51, 50))
        self.assertTrue(should_record_episode(100, 50))


if __name__ == "__main__":
    unittest.main()
