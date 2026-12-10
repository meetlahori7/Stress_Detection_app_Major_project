import unittest

import numpy as np

from live_buffers import LiveState


class TestLiveBuffers(unittest.TestCase):
    def test_lossless_frame_sampling_and_capacity(self):
        state = LiveState(max_frames=4)
        frames = []
        for value in range(6):
            frame = np.full((32, 48, 3), value, dtype=np.uint8)
            frames.append(frame)
            state.add_frame(frame)

        sampled, _, _ = state.snapshot(frame_count=2)
        self.assertEqual(len(state.frames), 4)
        self.assertEqual([int(frame[0, 0, 0]) for frame in sampled], [2, 5])
        self.assertTrue(np.array_equal(sampled[0], frames[2]))
        self.assertLessEqual(len(state.frames[0][1]), frames[0].nbytes)

    def test_audio_retains_only_the_latest_window(self):
        state = LiveState(audio_window_s=1.0)
        for start in range(0, 30, 7):
            state.add_audio(np.arange(start, start + 7, dtype=np.float32), 10)

        _, audio, sample_rate = state.snapshot()
        np.testing.assert_array_equal(audio, np.arange(25, 35, dtype=np.float32))
        self.assertEqual(sample_rate, 10)
        self.assertEqual(state.audio_sample_count, 10)

    def test_reset_clears_live_buffers_and_scores(self):
        state = LiveState()
        state.add_frame(np.zeros((8, 8, 3), dtype=np.uint8))
        state.add_audio(np.ones(4, dtype=np.float32), 4)
        state.face = 0.7
        state.voice = 0.6

        state.reset()

        frames, audio, sample_rate = state.snapshot()
        self.assertEqual(frames, [])
        self.assertIsNone(audio)
        self.assertIsNone(sample_rate)
        self.assertIsNone(state.face)
        self.assertIsNone(state.voice)


if __name__ == "__main__":
    unittest.main(verbosity=2)
