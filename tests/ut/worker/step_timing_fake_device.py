"""A scripted NPU device for the step stage timing tests (torch.npu layer stand-in).

``FakeEvent`` replaces ``torch.npu.Event``: ``record`` stores the device's
stream position, ``query`` tells whether the device executed that far, and
``elapsed_time`` is the difference of two positions. ``FakeDevice`` executes
enqueued work only when a test calls ``complete_to``.
"""

from vllm_ascend.worker.v2 import step_timing as st


class FakeEvent:
    def __init__(self, enable_timing: bool = True, blocking: bool = False):
        self.enable_timing = enable_timing
        self.stamp_us = None

    def record(self, stream=None):
        self.stamp_us = FAKE_DEVICE.enqueue_us

    def query(self):
        return self.stamp_us is not None and self.stamp_us <= FAKE_DEVICE.completed_us

    def elapsed_time(self, end_event):
        assert self.enable_timing
        return (end_event.stamp_us - self.stamp_us) / 1000.0

    def synchronize(self):
        return None


class FakeDevice:
    def __init__(self):
        self.enqueue_us = 0.0
        self.completed_us = 0.0
        self.capturing = False

    def enqueue(self, microseconds):
        self.enqueue_us += microseconds

    def complete_to(self, microseconds):
        self.completed_us = max(self.completed_us, min(microseconds, self.enqueue_us))

    def complete_all(self):
        self.completed_us = self.enqueue_us

    def reset(self):
        self.__init__()


FAKE_DEVICE = FakeDevice()


def make_ring(**kwargs):
    return st.StepStageEventRing(
        new_event=FakeEvent,
        current_stream=lambda: None,
        capturing=lambda: FAKE_DEVICE.capturing,
        **kwargs,
    )


def record_step(ring, durations, with_draft=True):
    """Run one step on ``ring`` whose stages take ``durations`` of device time."""
    ring.begin_step()
    ring.mark(st.PREPARE_START)
    boundaries = [st.FORWARD_START, st.FORWARD_END, st.SAMPLING_START, st.SAMPLING_END]
    for boundary, microseconds in zip(boundaries, durations):
        FAKE_DEVICE.enqueue(microseconds)
        ring.mark(boundary)
    if with_draft:
        FAKE_DEVICE.enqueue(durations[4])
        ring.mark(st.DRAFT_END)
    return ring.take_step()


def stamp_us(step, boundary):
    return step.events[boundary].stamp_us
