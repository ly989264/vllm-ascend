"""Per-process metrics ports of Mooncake for panel one (Mooncake Client and P->D KV transfer boards).

Opt-in through the node file ``pd_metrics.json`` in the folder of ``VLLM_LOGGING_CONFIG_PATH`` (the panel-two node
files). Without the file, or with ``ports_enabled`` not true, nothing changes. Each process opens its own ports:

  transfer engine of the P->D connector (global TE)      te_base       + slot
  store client (workers and scheduler-side clients)      client_base   + slot
  transfer engine the store creates for itself           store_te_base + slot

The node file has one section per side ("sides": {"P": {...}, "D": {...}}), each with its three bases, its segment
length and the configuration its range was computed from (``basis``); P and D containers may share the folder, so the
file is the same for both. A process takes the section whose basis matches its own configuration.

where slot is the worker's global rank (``get_global_rank``), or ``scheduler_slot_offset`` + the data-parallel index for
a scheduler-side store client, which has no world group. These are the rules panel one's scrape configuration uses.

A transfer engine reads ``MC_TE_METRIC*`` when it is constructed, so the variables are set just before each one. A
store client gets ``enable_client_http_server`` / ``client_http_port`` as setup arguments.

A port is not opened (one WARNING line, the process runs on) when: the slot is unknown; the slot is not below the
segment length; the port is outside 1-65535 (Mooncake's setup() would then fail and stop vLLM); or the configuration
the port range was computed from (``basis``) matches no section, or matches two sections with different bases. Only
the items this process can see are compared. Standard library and vLLM's logger only.
"""
from __future__ import annotations

import json
import os
import threading

from vllm.logger import init_logger

# Under vLLM's logger, so the PD_METRICS lines (INFO included) reach the vLLM log through vLLM's own handlers.
logger = init_logger("vllm.pd_metrics")

NODE_FILE = "pd_metrics.json"
_lock = threading.Lock()
_conf: dict | None = None
_conf_read = False
_registered: dict = {}
_reported: set = set()
_set_by_us: set = set()


def node_file_path() -> str | None:
    cfg = os.environ.get("VLLM_LOGGING_CONFIG_PATH", "")
    return os.path.join(os.path.dirname(cfg), NODE_FILE) if cfg else None


def _load() -> dict | None:
    """The node file, read once per process; None (ports off) when it is absent, unreadable or switched off."""
    global _conf, _conf_read
    with _lock:
        if _conf_read:
            return _conf
        _conf_read = True
        path = node_file_path()
        if not path or not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                conf = json.load(f)
        except (OSError, ValueError) as exc:
            logger.warning("PD_METRICS node file %s unreadable (%s): metrics ports not opened", path, exc)
            return None
        if conf.get("ports_enabled") is not True:
            return None
        _conf = conf
        return _conf


def _say_once(key: str, text: str, *args) -> None:
    with _lock:
        if key in _reported:
            return
        _reported.add(key)
    logger.warning(text, *args)


def register(parallel_config, vllm_config=None) -> None:
    """Remember this process's parallel config (and the full config when the caller has it) for the ports."""
    if parallel_config is not None:
        _registered["parallel"] = parallel_config
    if vllm_config is not None:
        _registered["vllm"] = vllm_config


def _basis_mismatch(section: dict, pc) -> str | None:
    """The first basis item of a side's section that differs from what this process sees, or None. Items it cannot see
    are skipped."""
    basis = section.get("basis") or {}
    seen = {}
    for name in ("tensor_parallel_size", "pipeline_parallel_size", "prefill_context_parallel_size"):
        if getattr(pc, name, None) is not None:
            seen[name] = getattr(pc, name)
    dp_size = getattr(pc, "data_parallel_size", None)
    dp_index = getattr(pc, "data_parallel_index", None)
    rpc = getattr(pc, "data_parallel_rpc_port", None)
    if rpc is not None:
        seen["data_parallel_rpc_port"] = rpc
    vc = _registered.get("vllm")
    transfer = getattr(vc, "kv_transfer_config", None) if vc is not None else None
    # Under MultiConnector each child sees its own KVTransferConfig: only the Mooncake P2P connector's kv_port is the
    # basis (the cache-pool connector's is vLLM's default and says nothing about the side).
    name = str(getattr(transfer, "kv_connector", "") or "") if transfer is not None else ""
    if name.startswith("Mooncake") and "Store" not in name and getattr(transfer, "kv_port", None) is not None:
        seen["kv_port"] = transfer.kv_port
    for name, value in seen.items():
        if name in basis and basis[name] is not None and int(basis[name]) != int(value):
            return "%s=%s (port range computed for %s)" % (name, value, basis[name])
    want = basis.get("data_parallel_size")
    if want is not None:
        # A dense model's engine may see data_parallel_size 1; the DP index is always the true one.
        if dp_size is not None and int(dp_size) > 1 and int(dp_size) != int(want):
            return "data_parallel_size=%s (port range computed for %s)" % (dp_size, want)
        if dp_index is not None and int(dp_index) >= int(want):
            return "data_parallel_index=%s (port range computed for %s ranks)" % (dp_index, want)
    return None


def _section(conf: dict, pc) -> tuple[dict | None, str | None]:
    """(the side's section for this process, None) or (None, why no section applies)."""
    sides = conf.get("sides") or {}
    matches, why = [], []
    for name in sorted(sides):
        w = _basis_mismatch(sides[name], pc)
        if w is None:
            matches.append(name)
        else:
            why.append("%s: %s" % (name, w))
    if not matches:
        return None, "; ".join(why) or "no side in the node file"
    keys = {tuple(sides[m].get(k) for k in ("te_base", "client_base", "store_te_base", "segment")) for m in matches}
    if len(keys) > 1:
        return None, "the configuration matches sides %s, whose ports differ" % "/".join(matches)
    return sides[matches[0]], None


def _port(kind: str, scheduler_client: bool = False) -> int | None:
    """This process's port of kind "te", "client" or "store_te", or None (not opened)."""
    conf = _load()
    if conf is None:
        return None
    pc = _registered.get("parallel")
    if pc is None:
        try:
            from vllm.config import get_current_vllm_config

            pc = get_current_vllm_config().parallel_config
        except Exception:
            pc = None
    if pc is None:
        _say_once("noconf", "PD_METRICS parallel config unknown in this process: metrics ports not opened")
        return None
    section, why = _section(conf, pc)
    if section is None:
        _say_once("basis", "PD_METRICS %s: metrics ports not opened; run the panel-two ports and precheck again", why)
        return None
    base = section.get(kind + "_base")
    if base is None:
        return None
    if scheduler_client:
        dp_index = getattr(pc, "data_parallel_index", None)
        if dp_index is None:
            dp_index = getattr(pc, "data_parallel_rank", 0)
        slot = int(conf.get("scheduler_slot_offset", 1000)) + int(dp_index)
    else:
        try:
            from vllm_ascend.distributed.parallel_state import get_global_rank

            slot = int(get_global_rank(pc))
        except Exception as exc:
            _say_once("slot-" + kind, "PD_METRICS rank of this process unknown (%s): %s metrics port not opened",
                      type(exc).__name__, kind)
            return None
    segment = int(section.get("segment", 0))
    port = int(base) + slot
    if not 0 <= slot < segment or not 0 < port <= 65535:
        _say_once("range-" + kind, "PD_METRICS %s port %d (slot %d) outside its segment of %d: not opened",
                  kind, port, slot, segment)
        return None
    return port


def _set_te_env(port: int, kind: str) -> None:
    conf = _conf or {}
    # Every value is computed before the first variable is written: an error leaves the environment unchanged.
    values = {
        "MC_TE_METRIC": "1",
        "MC_TE_METRIC_INTERVAL_SECONDS": str(int(conf.get("te_metric_interval_s", 3600))),
        "MC_TE_METRIC_HTTP_PORT": str(int(port)),
    }
    os.environ.update(values)
    _set_by_us.add("MC_TE_METRIC_HTTP_PORT")
    logger.info("PD_METRICS transfer engine (%s) metrics port %d", kind, port)


def before_global_te() -> None:
    """GlobalTE.get_transfer_engine, just before TransferEngine(): this process's TE metrics port."""
    try:
        port = _port("te")
        if port is not None:
            _set_te_env(port, "connector")
    except Exception as exc:  # never stop the engine for a metrics port
        _say_once("te-error", "PD_METRICS transfer engine port not set: %s", exc)


def store_setup(backend) -> dict:
    """MooncakeBackend._setup_store, before store.setup(): the store client's setup arguments ({} when off), and the
    TE metrics port of a transfer engine the store creates for itself."""
    try:
        register(backend.parallel_config)
        scheduler_client = not getattr(backend, "_contribute_memory", True)
        owns_te = bool(
            getattr(backend, "_use_fabric_mem", False)
            or getattr(backend, "_use_store_independent_te", False)
            or getattr(getattr(backend, "_prefetch_conf", None), "use_dict_setup", False)
        )
        if owns_te and not scheduler_client:
            port = _port("store_te")
            if port is not None:
                _set_te_env(port, "store")
            elif "MC_TE_METRIC_HTTP_PORT" in _set_by_us:
                # the connector's port must not be taken a second time by the store's own engine
                os.environ["MC_TE_METRIC_HTTP_PORT"] = "0"
        port = _port("client", scheduler_client=scheduler_client)
        if port is None:
            return {}
        logger.info("PD_METRICS store client metrics port %d", port)
        return {"enable_client_http_server": True, "client_http_port": port}
    except Exception as exc:
        _say_once("client-error", "PD_METRICS store client port not set: %s", exc)
        return {}
