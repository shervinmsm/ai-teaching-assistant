from __future__ import annotations

from queue import Queue
from threading import Event
from types import SimpleNamespace
import unittest

import numpy as np

from audio.manager import _AudioQueueItem, _AudioWorker
from audio.playback import AudioPlayback


class AudioPlaybackLifecycleTests(unittest.TestCase):
    def _create_playback(self) -> tuple[AudioPlayback, list[None]]:
        finished: list[None] = []
        playback = AudioPlayback(
            1,
            on_finished=lambda: finished.append(None),
        )
        playback._stream = SimpleNamespace(active=True)
        playback.sample_rate = 24_000
        playback._channels = 1
        return playback, finished

    def _callback(
        self,
        playback: AudioPlayback,
        frames: int,
    ) -> np.ndarray:
        outdata = np.zeros((frames, 1), dtype=np.float32)
        playback._audio_callback(outdata, frames, None, None)
        return outdata[:, 0]

    def test_temporary_empty_queue_waits_for_another_chunk(self) -> None:
        playback, finished = self._create_playback()
        playback.queue_audio(np.ones(1, dtype=np.float32), 24_000)
        np.testing.assert_array_equal(self._callback(playback, 1), [1.0])
        self.assertTrue(playback.is_playing)
        self.assertEqual(finished, [])

        playback.queue_audio(np.full(1, 0.2, dtype=np.float32), 24_000)
        np.testing.assert_allclose(self._callback(playback, 1), [0.2])
        self.assertTrue(playback.is_playing)

        playback.end_audio_stream()
        self.assertFalse(playback.is_playing)
        self.assertEqual(len(finished), 1)

    def test_end_of_stream_waits_for_final_chunk_drain(self) -> None:
        playback, finished = self._create_playback()
        playback.queue_audio(np.array([0.1, 0.2]), 24_000)
        playback.end_audio_stream()

        np.testing.assert_allclose(self._callback(playback, 1), [0.1])
        self.assertTrue(playback.is_playing)
        self.assertEqual(finished, [])

        np.testing.assert_allclose(self._callback(playback, 1), [0.2])
        self.assertFalse(playback.is_playing)
        self.assertEqual(len(finished), 1)

    def test_partial_chunks_are_preserved_across_callbacks(self) -> None:
        playback, _ = self._create_playback()
        playback.queue_audio(
            np.array([0.1, 0.2, 0.3, 0.4]),
            24_000,
        )

        np.testing.assert_allclose(self._callback(playback, 2), [0.1, 0.2])
        np.testing.assert_allclose(self._callback(playback, 2), [0.3, 0.4])

    def test_multiple_chunks_play_in_fifo_order(self) -> None:
        playback, _ = self._create_playback()
        playback.queue_audio(np.array([0.1, 0.2]), 24_000)
        playback.queue_audio(np.array([0.3, 0.4]), 24_000)

        np.testing.assert_allclose(
            self._callback(playback, 4),
            [0.1, 0.2, 0.3, 0.4],
        )

    def test_stale_end_of_stream_is_ignored_by_audio_worker(self) -> None:
        queue = Queue(maxsize=2)
        worker = _AudioWorker(
            queue,
            Queue(),
            Event(),
            Event(),
            lambda *arguments: None,
            lambda *arguments: None,
            lambda *arguments: None,
        )
        playback = SimpleNamespace(end_audio_stream=lambda: ended.append(None))
        ended: list[None] = []
        worker._playback = playback
        worker._playback_turn_id = 8
        worker._playback_generation = 3
        queue.put(
            _AudioQueueItem(
                audio=None,
                sample_rate=0,
                turn_id=7,
                generation=2,
                end_of_stream=True,
            )
        )

        worker.drain_audio_queue()

        self.assertEqual(ended, [])
        queue.put(
            _AudioQueueItem(
                audio=None,
                sample_rate=0,
                turn_id=8,
                generation=3,
                end_of_stream=True,
            )
        )
        worker.drain_audio_queue()
        self.assertEqual(len(ended), 1)


if __name__ == "__main__":
    unittest.main()
