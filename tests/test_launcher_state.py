"""Persisted state across sessions: a reused PID must not look like a running server."""

from __future__ import annotations

import os

import psutil

from kaggleui.launcher import _running


def test_stale_pid_is_not_running():
    me = psutil.Process(os.getpid())
    stale = {"pid": os.getpid(), "status": "running", "url": "https://old.trycloudflare.com",
             "process_started_at": me.create_time() - 500}
    assert not _running(stale)


def test_matching_process_start_time_is_running():
    me = psutil.Process(os.getpid())
    assert _running({"pid": os.getpid(), "status": "running", "process_started_at": me.create_time()})


def test_reused_pid_without_start_time_checks_the_cmdline():
    # pytest is alive at this PID, but it isn't a KaggleUI server.
    assert not _running({"pid": os.getpid(), "status": "running"})


def test_stopped_or_missing_state_is_not_running():
    assert not _running(None)
    assert not _running({"pid": os.getpid(), "status": "stopped"})
    assert not _running({"pid": None, "status": "running"})
