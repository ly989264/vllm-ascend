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

"""Mounts the platform-scope hooks of the on-demand trace.

The timeline points are the typed hooks in ``vllm_ascend/trace/hooks.py``;
this module only mounts the ``platform`` scope. The platform package imports
it when ``VLLM_ASCEND_TRACE`` is ``1``.
"""

from vllm_ascend.trace import apply_trace_patches

apply_trace_patches("platform")
