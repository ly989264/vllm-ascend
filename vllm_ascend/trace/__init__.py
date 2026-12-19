#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""On-demand request timeline tracing for vLLM Ascend.

The trace runs only when ``VLLM_ASCEND_TRACE`` is ``1``. It is the Mode 2
diagnostic of the execution plane: every timestamp and duration is read
from the monotonic clock, the device time of the model execution stages
comes from the step stage event ring of the model runner, and the records
reach the log files through a writer thread instead of on the calling
thread. The resident mode never writes a per-step record.

The timeline output and ``tools/trace`` keep working as before; see
``README.md``.
"""

from vllm_ascend.trace.patcher import apply_trace_patches
from vllm_ascend.trace.utils import flush_trace, log_action, log_raw, record_step_stages, trace_enabled

__all__ = [
    "apply_trace_patches",
    "flush_trace",
    "log_action",
    "log_raw",
    "record_step_stages",
    "trace_enabled",
]
