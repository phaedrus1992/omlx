# SPDX-License-Identifier: Apache-2.0
"""Scheduling priority for the threads that feed the GPU."""

import ctypes
import logging
import os
import sys

logger = logging.getLogger(__name__)

_QOS_CLASS_USER_INTERACTIVE = 0x21


def prioritize_gpu_thread() -> None:
    """Give the calling thread the user-interactive QoS class on macOS.

    A thread at the default class waits behind compilers and backups on a busy
    Mac, and the GPU has no work while it waits.
    """
    if sys.platform != "darwin":
        return
    error = ctypes.CDLL(None).pthread_set_qos_class_self_np(
        _QOS_CLASS_USER_INTERACTIVE, 0
    )
    if error:
        logger.warning(
            "Cannot raise the priority of the engine thread: %s. "
            "Decode can slow down while other programs load the CPU.",
            os.strerror(error),
        )
