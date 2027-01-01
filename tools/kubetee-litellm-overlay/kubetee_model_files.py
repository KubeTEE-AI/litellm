# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Which model files a provider's machine checked before its model server started: ``model_files`` in the
envelope of ``kubetee_aci_evidence``.

A receipt names the public session record of the machine that answered. For a machine Phala runs itself, that record
holds the machine's own evidence: a TDX quote, the boot log and the start file (a docker compose file inside dstack's
``app_compose``). The files come from the machine's evidence. Which host and which model of the machine this is about
is what the record says, signed by the provider's attested gateway through the receipt. ``read``:

1. The quote verifies (``kubetee_redpill_receipts.check_quote``: signature up to Intel's root, debug off, TCB policy)
   and its REPORTDATA binds the TLS key the record names: SHA-256 of the signing address and the key, then a nonce.
2. The boot log replays to RTMR0-3 of the quote, the SHA-256 of the start file is its ``compose-hash`` event, from
   before ``system-ready``, and MRTD, RTMR1 and RTMR2 follow from the OS image it names.
3. That image is one of ``OS_IMAGES``: the system is what measures the start file and then starts it. The start file
   says where a request for the record's host goes (``_way``): from the machine's one public port to the service that
   ends TLS, to a proxy, whose settings are read line by line, to the guard with the certificate of that host, to one
   model server. No other service has the name of one of these, shares its address or its processes, or has a right that
   services of its kind did not have so far (``_apart``).
4. That server starts in a form this module knows (``_START``): a check script over a list and a snapshot of a full
   commit, once or more, and only then the server. The script is one of ``CHECK_SCRIPTS``, the lists stand in the same
   start file, every path the server loads from is a snapshot that was checked, and it serves the record's model. Every
   option and variable it gets is one of ``_OPTIONS`` and ``_VARIABLES``: another could name something else to load, or
   let somebody load it later.

``state`` says what came out: ``checked_at_start``; ``not_stated``: the evidence is good, but point 3 or 4 found another
form; ``evidence_not_verified``: a part of point 1 or 2 failed; ``not_in_record``: the record of this kind of upstream
says nothing of the model's files; ``not_checked``: no result yet, or none was possible. Every one but the first has a
``reason``. No state changes an answer, its outcome or ``verified``, and no request waits for one (``Records.read``).

With ``checked_at_start``: ``model``, the name the record has for it; ``repository`` and ``revision`` on Hugging Face;
``files``, how many the list has; ``list_sha256``, of the list as it stands in the start file, one line
``<sha256>  <path>`` per file; ``compose_hash``; and ``also``, the same for each add-on and draft model the server loads
beside it.

What it does not show: that an answer was computed with those files. They were checked when the server started, and
this says nothing of a later change on the disk, or of what the programs in the images do, those of the other services
too; the images are pinned by digest and not read here. Which host and which model it is about is the record's word:
the provider's attested gateway stands for it, the machine's evidence does not. The repository's name says whose files
they are: a smaller version of a model that somebody else made is that version. Whether the list is what Hugging Face
publishes for the commit is not compared here: ``client_checks/check_model_files.py`` does it, for anyone.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

import yaml

import kubetee_redpill_evidence as evidence
import kubetee_redpill_receipts as receipts

CHECKED: Final = "checked_at_start"
NOT_STATED: Final = "not_stated"
NOT_VERIFIED: Final = "evidence_not_verified"
NOT_IN_RECORD: Final = "not_in_record"
NOT_CHECKED: Final = "not_checked"

VERIFIER: Final = "private-ai-verifier/phala-direct/v1"  # the records that hold the evidence of a machine Phala runs
# dstack's published ``os_image_hash`` (github.com/Dstack-TEE/dstack, releases): 0.6.7, 0.6.8, 0.6.9. In all three the
# system measures ``app_compose``, runs ``init_script``, then starts the compose file with the allowed names as its
# environment (os/common/rootfs/app-compose.sh and dstack-prepare.sh are the same files).
OS_IMAGES: Final = frozenset({
    "e6cd2f2dad00b90830f6e4b647d98056e580590adbf70b3449830c6e69de7ca5",
    "c85866a6d545383b7dfd3d8b87196b441a6db420074e7d63ba67bf1b8025785b",
    "ab7d37e4c0b16cad5131c564787ff17c68d7fa4581d05e1ab1ccbda4d9da77e0"})
# Phala's check script, read line by line. ``check.sh LIST SNAPSHOT``: every line of the list is a SHA-256 and a plain
# relative path, no path twice; the snapshot is a directory of the Hugging Face cache named after its commit and holds
# exactly those files; each file has its SHA-256; anything else ends with a status other than 0. With LIST alone, or
# with a third argument, it does not read the files: ``_START`` accepts neither.
CHECK_SCRIPTS: Final = frozenset({"1882d89cc1f458c75822470cc62123e1a01a1aee9b70265787177bafbf2f53d2"})
# Scripts the system runs before the compose file. This one checks a signature on the operator's user config.
INIT_SCRIPTS: Final = frozenset({"31bdb7e71f97cdfdbb9360976dfc7bc30edfb4cce58cbfe43e9481db6a5dd605"})
# Names the operator gives values for that are not measured. None changes how docker compose reads the file.
OPERATOR_VALUES: Final = frozenset({"CERTBOT_EMAIL", "CLOUDFLARE_API_TOKEN", "LOKI_WRITE_PASSWORD", "TOKEN"})

CONCURRENCY: Final = 2  # records read at once: each is up to receipts.MAX_DOCUMENT_BYTES
RETRY_AFTER: Final = 300  # seconds until a session without a result is tried again
SECONDS: Final = 60  # for one record, with its fetch and that of Intel's collateral

_log: Final = logging.getLogger("kubetee.provider_evidence")


class NotStated(Exception):
    """The start file does not show it. The text is fixed, never evidence content."""


def _need(condition: object, why: str) -> None:
    if not condition:
        raise NotStated(why)


def _match(pattern: str | re.Pattern[str], text: str, why: str) -> re.Match[str]:
    found: Final = re.fullmatch(pattern, text)
    if found is None:
        raise NotStated(why)
    return found


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --- the start file -------------------------------------------------------------------------------------------

CHECK: Final = "/etc/weights/check.sh"
_SNAPSHOT: Final = r"/hub/models--[A-Za-z0-9_.-]{1,200}/snapshots/[0-9a-f]{40}"
_ONE_CHECK: Final = rf"sh {re.escape(CHECK)} /etc/weights/[a-z0-9_.-]{{1,100}}\.sha256 {_SNAPSHOT}"
# The whole script of ``sh -ec``. A step that fails ends it: nothing stands between the steps but ``&&``.
_START: Final = re.compile(
    r"(?:printf '%s\\n' 'weight verification started'\n"
    rf"|nested=\$\(find {_SNAPSHOT} -mindepth 1 -maxdepth 1 -type d -print -quit\)\nif \[ -n \"\$nested\" \]; then\n"
    r"  echo \"unexpected directory in the NVFP4 snapshot: \$nested\" >&2\n  exit 1\nfi\n)?"
    rf"(?P<checks>{_ONE_CHECK}(?: && {_ONE_CHECK}){{0,15}})"
    r"(?: && printf '%s  %s\\n' [0-9a-f]{64} /etc/[a-z0-9_/.-]{1,100} \| sha256sum --check --quiet)?"
    r"(?: && printf '%s\\n' 'weight verification passed')?"
    r" && exec (?P<server>(?:sglang|vllm) serve )?\"\$@\"\n?")
_MOUNT: Final = re.compile(r"[A-Za-z0-9_./-]+:(/[a-z./-]+)(:ro)?")
_MOUNTS: Final = frozenset({"/hub", "/root/.cache", "/root/.cache/huggingface/hub", "/runtime-cache", "/jit"})
_CONFIG: Final = re.compile(r"/etc/[a-z0-9]+/[a-z0-9_-][a-z0-9_.-]*\.(?:sh|sha256|json|jinja)")
_WORD: Final = r"[A-Za-z0-9_.,:+-]*"
# The variables and options of the servers that ran on 31 December 2026, each with the values it may have where a plain
# word is not enough. Another one may name something to load, or open a way to load it later: it is read and added here.
_VARIABLES: Final[Mapping[str, str]] = {
    **dict.fromkeys("""
        CUDA_VISIBLE_DEVICES HF_HUB_DISABLE_TELEMETRY HF_HUB_OFFLINE NVIDIA_DISABLE_REQUIRE NVIDIA_DRIVER_CAPABILITIES
        NVIDIA_VISIBLE_DEVICES OMP_NUM_THREADS PYTHONUNBUFFERED PYTORCH_CUDA_ALLOC_CONF REQUEST_TIMEOUT
        SGLANG_AUTO_NUMA_BIND SGLANG_DISABLE_DFLASH2_FUSED_SELECT SGLANG_DISABLE_DFLASH_AUX_GRAPH
        SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND SGLANG_DSPARK_ENABLE_ASYNC_D2H SGLANG_DSPARK_ENABLE_PACKED_ACCEPT_SNAPSHOT
        SGLANG_ENABLE_DFLASH_DRAFT_KV_RING SGLANG_ENABLE_FP8_SMALL_M_W8A16 SGLANG_ENABLE_LORA_DUAL_GRAPH
        SGLANG_ENABLE_MLP_SYNC_METADATA_FILL SGLANG_ENABLE_RANK_CONSENSUS_CHECKER SGLANG_ENABLE_SM103_MHC_MIX
        SGLANG_ENABLE_SPEC_RELAY_FUSED_GATHER SGLANG_ENGRAM_DROP_PAGE_CACHE SGLANG_ENGRAM_PREFAULT_THREADS
        SGLANG_HICACHE_CUDA_HOST_ALLOC SGLANG_HICACHE_MIN_PREFIX_TOKENS SGLANG_JIT_DEEPGEMM_FAST_WARMUP SGLANG_K3_AR_FUSION
        SGLANG_LOG_PREFILL_GRAPH_TIMING SGLANG_MAX_NEW_TOKENS_LIMIT SGLANG_MAX_THINK_TOKENS SGLANG_NUMA_BIND_V2
        SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH SGLANG_OPT_DSV41_BLOCKWISE_REJECTION SGLANG_OPT_DSV41_DSPARK_MID_FOLD
        SGLANG_OPT_DSV41_DSPARK_POST_FOLD SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE
        SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH
        SGLANG_OPT_DSV41_PREFILL_GRAPH_ATTENTION_MAX_TOKENS SGLANG_OPT_DSV41_PREFILL_GRAPH_SOURCE_PROJECTIONS
        SGLANG_OPT_DSV41_REUSE_PREFILL_COMBINED_INDICES SGLANG_OPT_DSV41_SINGLE_PREFILL_CANDIDATE_BUILD
        SGLANG_OPT_ENGRAM_HASH_IN_LOOKUP SGLANG_OPT_ENGRAM_PRIVATE_NATIVE_STAGING
        SGLANG_OPT_ENGRAM_PRIVATE_PIPELINED_STAGING SGLANG_OPT_H2D_INTS_BY_KERNEL SGLANG_OPT_PREFILL_IDS_SIDE_STREAM
        SGLANG_OPT_SCHEDULER_SHM_SYNC SGLANG_OPT_USE_EARLY_PDL_MHC_POST SGLANG_RAGGED_VERIFY_MODE TRANSFORMERS_OFFLINE
        """.split(), _WORD),
    # Where caches go.
    **dict.fromkeys("""
        CUDA_CACHE_PATH FLASHINFER_WORKSPACE_BASE HF_HOME HF_HUB_CACHE HF_MODULES_CACHE SGLANG_CACHE_DIR
        SGLANG_JIT_CACHE_DIR TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR VLLM_CACHE_ROOT XDG_CACHE_HOME
        """.split(), r"/hub|/(?:jit|runtime-cache|root/\.cache)(?:/[a-z-]+)*"),
    "SGLANG_LOGGING_CONFIG_PATH": _CONFIG.pattern,  # and one of the files in the start file
    "TOKEN": ".*", "VLLM_API_KEY": ".*",  # what the operator gives, for requests to the server
}
_NAME, _MODEL, _DRAFT, _ADD_ONS = "--served-model-name", "--model-path", "--speculative-draft-model-path", "--lora-paths"
_WITH_PATHS: Final = frozenset({_NAME, _MODEL, _DRAFT, _ADD_ONS, "--chat-template"})  # looked at one by one
_OPTIONS: Final[Mapping[str, str]] = {
    **dict.fromkeys("""
        --attention-backend --boundary-reduction --chunked-prefill-size --constrained-json-disable-any-whitespace
        --context-length --cuda-graph-backend-decode --cuda-graph-backend-prefill --cuda-graph-bs-decode
        --cuda-graph-max-bs-decode --cuda-graph-max-bs-prefill --dcp-size --decode-attention-backend
        --default-priority-value --disable-prefill-cuda-graph --disable-radix-cache --disable-shared-experts-fusion
        --dist-timeout --dsa-decode-backend --dsa-prefill-backend --dtype --enable-cache-report
        --enable-dynamic-batch-tokenizer --enable-hierarchical-cache --enable-linear-replayssm-spec --enable-lora
        --enable-metrics --enable-multimodal --enable-priority-scheduling --enable-request-time-stats-logging
        --enable-strict-thinking
        --ep-size --gdn-prefill-backend --gpu-memory-utilization --grammar-backend --hicache-host-memory-mode
        --hicache-io-backend --hicache-mem-layout --hicache-ratio --hicache-write-policy --host --image-processor-backend
        --is-embedding --kv-cache-dtype --kv-cache-memory-bytes --linear-attn-decode-backend --linear-attn-prefill-backend
        --linear-attn-verify-backend --linear-replayssm-cache-len --lora-backend --lora-strict-loading
        --lora-target-modules --mamba-full-memory-ratio --mamba-radix-cache-strategy --mamba-ssm-dtype --max-device-loras
        --max-lora-rank --max-loras-per-batch --max-model-len --max-num-batched-tokens --max-num-seqs --max-prefill-tokens
        --max-queued-requests --max-running-requests --max-total-tokens --media-url-max-file-size-mb --mem-fraction-static
        --mm-preprocess-cache-size-mb --mm-processor-cache-gb --no-allow-local-media-files --no-allow-private-media-hosts
        --no-enable-decoder-swa-bounded-replay --no-enable-prefix-caching --no-ple-offload-embedding --page-size --port
        --prefill-attention-backend --prefill-decode-interval --prefill-decode-interval-min-bs --qsa-indexer-dtype
        --quantization --reasoning-parser --sampling-backend --schedule-low-priority-values-first --schedule-policy
        --speculative-algorithm --speculative-dflash-block-size
        --speculative-draft-attention-backend --speculative-draft-kv-cache-dtype --speculative-dspark-block-size
        --speculative-eagle-topk --speculative-num-draft-tokens --speculative-num-steps
        --stream-response-default-include-usage --swa-full-tokens-ratio --swa-prefix-tails --tokenizer-backend
        --tokenizer-worker-num --tool-call-parser --tp --tp-size --trust-remote-code --watchdog-timeout
        --weight-loader-prefetch-checkpoints
        """.split(), r"[A-Za-z0-9_.+-]+"),
    "--default-chat-template-kwargs": r'\{"thinking": ?(?:true|false)\}',
    "--engram-config": r'\{"placement":"cpu_private"\}',
    "--json-model-override-args": r'\{"(?:eos_token_id":\[[0-9,]+\]|is_matryoshka":true)\}',
    "--limit-mm-data-per-request": r'\{"image": ?[0-9]+\}',
    "--limit-mm-per-prompt": r'\{"(?:audio|image)":[0-9]+(?:,"video":[0-9]+)?\}',
    "--load-format": "safetensors",
    "--mm-processor-kwargs": r'(?:"(?:images_kwargs|size|longest_edge|shortest_edge|max_pixels)":|[0-9{},])+',
    "--model-loader-extra-config": r'\{"enable_multithread_load": ?true(?:,"num_threads":[0-9]+)?\}',
    "--preferred-sampling-params": r'\{"repetition_penalty":[0-9.]+\}',
    "--speculative-config": r'\{"method":"mtp","num_speculative_tokens":[0-9]+\}',
    "--uvicorn-access-log-exclude-prefixes": "/health|/metrics|/ready",
}
# A GET that changes nothing, from inside the server's container.
_ASKS_READY: Final = (r"CMD curl --fail --silent(?: --show-error)? --max-time [0-9]+(?: --output /dev/null)? "
                      r"http://127\.0\.0\.1:[0-9]+/(?:ready|health)")

# The services of a machine. Each has a form by the name of its image: what it may state, and what it may mount. Only
# the one that ends TLS and the guards, which ask for the machine's quote, get dstack's socket; only the first writes the
# certificate the quote is for; and only SGLang and one kind of guard have every right.
_IMAGE: Final = r"[A-Za-z0-9_./:-]+@sha256:[0-9a-f]{64}"
_SERVICE: Final = r"[a-z0-9][a-z0-9_-]{0,62}"
_PORT: Final = r"[1-9][0-9]{0,4}"
_PLAIN_KEYS: Final = frozenset({
    "image", "container_name", "depends_on", "environment", "healthcheck", "labels", "logging", "networks", "restart",
    "runtime", "stop_grace_period", "volumes"})
_SERVER_KEYS: Final = _PLAIN_KEYS | {"command", "configs", "deploy", "entrypoint", "init", "ipc", "shm_size", "ulimits"}
_SOCKET: Final = r"/var/run/(?P<socket>dstack|tappd)\.sock:/var/run/(?P=socket)\.sock(?::ro)?"
_OWN_FILES: Final = (
    r"(?!evidences|cert-data)[a-z][a-z0-9-]*:/[A-Za-z0-9_./-]+(?::ro)?"
    r"|/var/volatile/dstack/persistent/(?:\.cache|runtime-cache)(?:/[a-z0-9][a-z0-9.-]*)*:/[A-Za-z0-9_./-]+(?::ro)?"
    r"|(?P<log>/etc/machine-id|/run/log/journal):(?P=log):ro")
_ASKS_QUOTE: Final = rf"{_SOCKET}|evidences[a-z0-9-]*:/evidences:ro"
_INGRESS, _PROXY = "ghcr.io/dstack-tee/dstack-ingress:", "haproxy:"
_FORMS: Final[tuple[tuple[str, frozenset[str], str], ...]] = (
    (_INGRESS, _PLAIN_KEYS - {"healthcheck"} | {"ports"},
     rf"{_SOCKET}|cert-data[a-z0-9-]*:/etc/letsencrypt|evidences[a-z0-9-]*:/evidences"),
    (_PROXY, _PLAIN_KEYS | {"command", "configs"},
     r"(?:cert-data[a-z0-9-]*:/etc/letsencrypt|evidences[a-z0-9-]*:/evidences):ro"),
    ("ghcr.io/phala-network/phala-inference-guard:", _PLAIN_KEYS | {"privileged"}, _ASKS_QUOTE),
    ("ghcr.io/phala-network/pig-tail:", _PLAIN_KEYS | {"read_only", "tmpfs"}, _ASKS_QUOTE),
    ("ghcr.io/phala-network/sglang:", _SERVER_KEYS | {"privileged"}, _OWN_FILES),
    ("", _SERVER_KEYS | {"cap_add", "cap_drop", "cpus", "devices", "mem_limit", "network_mode", "pids_limit", "read_only",
                         "security_opt", "tmpfs", "user"}, _OWN_FILES))
_INGRESS_VARIABLES: Final[Mapping[str, str]] = {
    **dict.fromkeys(("CERTBOT_EMAIL", "CLOUDFLARE_API_TOKEN"), ".*"),  # what the operator gives
    **dict.fromkeys(("CLIENT_MAX_BODY_SIZE", "DNS_PROVIDER", "DOMAIN", "EVIDENCE_SERVER", "GATEWAY_DOMAIN", "PORT",
                     "PROXY_CONNECT_TIMEOUT", "PROXY_READ_TIMEOUT", "PROXY_SEND_TIMEOUT", "SET_CAA", "TIMEOUT_CLIENT",
                     "TIMEOUT_CONNECT", "TIMEOUT_SERVER"), _WORD),
    "DOMAINS": r"[a-z0-9.,\n-]*", "ROUTING_MAP": r"[a-z0-9=.:,\n-]*", "TARGET_ENDPOINT": rf"http://{_SERVICE}:{_PORT}"}
_FRONT_VARIABLES: Final[Mapping[str, str]] = {
    **dict.fromkeys(("BACKEND_READINESS_TIMEOUT_SECONDS", "LISTEN", "NVIDIA_DRIVER_CAPABILITIES", "NVIDIA_VISIBLE_DEVICES",
                     "PREDICTIVE_RUNNING_LIMIT", "PREDICTIVE_TPS_REFERENCE", "PREDICTIVE_WINDOW_CONCURRENCY",
                     "PROXY_TIMEOUT_SECONDS"), _WORD),
    "BACKEND_READINESS_PATH": "/ready|/health",
    "DSTACK_ENDPOINT": "/var/run/dstack\\.sock", "TLS_CERT_PATH": r"/evidences/cert-[a-z0-9.-]+\.pem", "TOKEN": ".*",
    "UPSTREAM": rf"http://{_SERVICE}:{_PORT}"}

PROXY_SETTINGS: Final = "/usr/local/etc/haproxy/haproxy.cfg"
_PROXY_COMMANDS: Final = (None, ["haproxy", "-f", PROXY_SETTINGS], f'sh -c "crond && haproxy -W -f {PROXY_SETTINGS}"')
_PROXY_HEALTH: Final = f"CMD haproxy -c -f {re.escape(PROXY_SETTINGS)}"
# Its other files, by their SHA-256. This one deletes old logs once a day and tells HAProxy to end or open its own.
_PROXY_SCRIPTS: Final = {"/etc/periodic/daily/haproxy-logrotate":
                         "349255afd0c33c1677279c9230b2071033c6ea864d3a46a28805aad884837ad9"}
_PROXY_SECTION: Final = re.compile(r"global|defaults|resolvers docker|(?:frontend|backend) [a-z0-9_]+")
_WHEN: Final = r"(?:if|unless) [A-Za-z0-9_ !|{}()/.-]+"
# Every line HAProxy may have. Which requests go where is only in ``bind``, ``use_backend``, ``default_backend`` and
# ``server``; the rest refuses, answers "ready", counts, or sets a header that says who asks. The operator's token stands
# in one of them as text ("\0" here): the system hands it over without line breaks, so it cannot add another line.
_PROXY_LINE: Final = re.compile("|".join((
    rf"bind \*:{_PORT}", r"default_backend [a-z0-9_]+", rf"use_backend [a-z0-9_]+ {_WHEN}",
    rf"server [a-z0-9_]+ {_SERVICE}:{_PORT} check(?: inter [0-9]+s rise [0-9]+ fall [0-9]+ init-state fully-down)?"
    r"(?: max(?:conn|queue) [0-9]+)* resolvers docker resolve-prefer ipv4 init-addr libc,none",
    r"nameserver dns 127\.0\.0\.11:53", r"(?:resolve_retries|retries|maxconn) [0-9]+", r"hold valid [0-9]+s",
    r"timeout [a-z-]+ [0-9]+s", r"mode http", r"log (?:stdout local0|global)", r"log-tag [a-z0-9-]+",
    r'log-format "[^"$\\\0]*"', r'set-var-fmt proc\.node_bearer "Bearer %\[env\(TOKEN\)\]"',
    r"option (?:dontlognull|http-keep-alive|http-no-delay|redispatch|forwardfor except 127\.0\.0\.0/8|httpchk GET /[a-z]+)",
    r"http-reuse safe", r"http-check expect status 200", r"http-response set-header X-Accel-Buffering no",
    r"http-request (?:set-header X-Real-IP|add-header X-Forwarded-For) %\[src\]",
    rf"http-request set-header X-User-Tier (?:default|priority) {_WHEN}",
    rf"http-request deny deny_status [0-9]+ {_WHEN}", rf"http-request set-path /(?:pig|v1)/metrics {_WHEN}",
    rf'http-request return status (?:200|503) content-type text/plain string "(?:not )?ready" {_WHEN}',
    r"stats (?:enable|hide-version|show-legends|show-node|refresh [0-9]+s|uri /haproxy-stats)",
    r"acl is_server_info path /server_info", r"acl is_loads path /v1/loads",
    r"acl (?!is_server_info |is_loads )[a-z0-9_]+ (?:method [A-Z]+|path(?:_beg)?(?: /[A-Za-z0-9_/-]*)+)",
    r"acl is_authorized req\.hdr\(Authorization\),secure_memcmp\(proc\.node_bearer\) -m bool",
    r'acl is_authorized hdr\(Authorization\) -m str "Bearer \0"')))
_PROXY_TOKEN: Final = re.compile(r"\$\{TOKEN:\?[A-Za-z -]+\}")
# The two routes of the server that the proxy may ask past the one in front: they tell its settings and its load.
_PROXY_READS: Final = frozenset({"if is_server_info or is_loads", "if { path /server_info /v1/loads }"})
_NO_WAY: Final = "the start file does not say which service answers for the host"
_ANOTHER_PROXY: Final = "the proxy in front of the server has a form this gateway does not know"


class _Yaml(yaml.SafeLoader):
    """Without what two YAML readers can take in two ways: a key given twice, and merged maps."""

    def flatten_mapping(self, node: Any) -> None:
        keys: Final = [key.value for key, _ in node.value if isinstance(key, yaml.ScalarNode)]
        if "<<" in keys or len(set(keys)) != len(keys):
            raise yaml.YAMLError("a key is repeated or merged")


def _whole(start: object) -> None:
    """Holds the limit for the file as it is read, with every part that stands under several names counted at each: a few
    lines can unfold to more than a machine holds."""
    left = 2 * evidence.MAX_COMPOSE_CHARS
    parts: Final = [start]
    while parts:
        part = parts.pop()
        left -= 1 + (len(part) if isinstance(part, str) else 0)
        _need(left > 0 and (part is None or isinstance(part, (dict, list, str, int, float))),
              "the start file is larger than this gateway reads")
        if isinstance(part, dict):
            parts.extend(part)
            parts.extend(part.values())
        elif isinstance(part, list):
            parts.extend(part)


def _text(value: object) -> str:
    """The text docker compose passes on: it writes ``$`` for ``$$``, and puts an unmeasured value for ``${NAME}``."""
    if not isinstance(value, str) or "$" in value.replace("$$", ""):
        raise NotStated("a part of the start command is not fixed text")
    return value.replace("$$", "$")


def _texts(value: object) -> list[str]:
    if not isinstance(value, list):
        raise NotStated("the start command is not a list of words")
    return [_text(word) for word in value]


def _variables(service: Mapping[str, Any], known: Mapping[str, str]) -> dict[str, str]:
    """The environment of a service: every name is a known one, with a value of the known form."""
    stated: Final = service.get("environment") or {}
    why: Final = "a service's environment is not one this gateway knows"
    # Before a value is written out: it can be a list of lists.
    _need(isinstance(stated, dict) and all(isinstance(value, (str, int, float)) for value in stated.values()), why)
    found: Final = {name: str(value) for name, value in stated.items()}
    _need(all(name in known and re.fullmatch(known[name], value) for name, value in found.items()), why)
    return found


def _words(service: Mapping[str, Any]) -> set[str]:
    """The words of the service's start command."""
    words: Final[set[str]] = set()
    for part in (service.get("command") or [], service.get("entrypoint") or []):
        for text in [part] if isinstance(part, str) else part:
            words.update(re.split(r"[\s\"'=,]+", _text(text)))
    return words


def _healthy(service: Mapping[str, Any], known: str) -> bool:
    return "healthcheck" not in service or re.fullmatch(known, " ".join(_texts(service["healthcheck"]["test"]))) is not None


def _given(service: Mapping[str, Any], configs: Mapping[str, Any], *more: str) -> dict[str, str]:
    """The files of the start file that the service gets, by their path in it."""
    files: Final[dict[str, str]] = {}
    for config in service.get("configs") or []:
        _need(len(files) < 32 and config.keys() <= {"source", "target", *more} and config["target"] not in files
              and configs[config["source"]].keys() == {"content"},
              "a service gets a file in a way this gateway does not know")
        files[config["target"]] = configs[config["source"]]["content"]
    return files


def _arguments(words: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    """The words before the first option, and the values of each option."""
    before: list[str] = []
    options: dict[str, list[str]] = {}
    values = before
    for word in words:
        _need(not re.match(r"-[A-Za-z]|--$", word), "the server has an option this gateway does not know")
        if not word.startswith("--"):
            values.append(word)
            continue
        name, given, value = word.partition("=")
        _need(name not in options, "the server has an option twice")
        values = options[name] = [value] if given else []
    return before, options


def _proxied(settings: str, port: str) -> tuple[str, list[tuple[str, str]]]:
    """Where HAProxy sends the requests for ``port``: the address it does by default, and the others with their condition."""
    sections: Final[dict[str, list[str]]] = {}
    lines: list[str] = []
    for line in _text(_PROXY_TOKEN.sub("\0", settings)).split("\n"):
        setting = re.sub(" +", " ", line).strip(" ")
        if _PROXY_SECTION.fullmatch(setting):
            _need(setting not in sections, _ANOTHER_PROXY)
            lines = sections[setting] = []
        elif setting and not setting.startswith("#"):
            _need(_PROXY_LINE.fullmatch(setting), _ANOTHER_PROXY)
            lines.append(setting)
    servers: Final = {name.removeprefix("backend "): [line.split(" ")[2] for line in held if line.startswith("server ")]
                      for name, held in sections.items() if name.startswith("backend ")}
    doors: Final = [name for name, held in sections.items() if f"bind *:{port}" in held]
    _need(len(doors) == 1 and doors[0].startswith("frontend "), _NO_WAY)
    default: Final = [servers[line.split(" ")[1]] for line in sections[doors[0]] if line.startswith("default_backend ")]
    _need(len(default) == 1 and len(default[0]) == 1, _NO_WAY)
    used: Final = [line.split(" ", 2)[1:] for line in sections[doors[0]] if line.startswith("use_backend ")]
    _need(all(len(servers[backend]) <= 1 for backend, _ in used), _ANOTHER_PROXY)
    return default[0][0], [(address, when) for backend, when in used for address in servers[backend]]


def _way(services: Mapping[str, Any], configs: Mapping[str, Any], host: str) -> tuple[list[str], str]:
    """The services a request for ``host`` goes through, and the port of the last, the model server: the one with the
    machine's public port ends TLS, a proxy takes the request to the guard of the model, and that one to the server."""
    entries: Final = [name for name, service in services.items() if "ports" in service]
    _need(len(entries) == 1 and services[entries[0]]["ports"] == ["443:443"]
          and services[entries[0]]["image"].startswith(_INGRESS), "not one known service has the machine's public port")
    ingress: Final = services[entries[0]]
    said: Final = _variables(ingress, _INGRESS_VARIABLES)
    routes: Final = [tuple(line.split("=")) for line in re.split("[,\n]", said["ROUTING_MAP"]) if line] if said.get(
        "ROUTING_MAP") else [(said["DOMAIN"], said["TARGET_ENDPOINT"].removeprefix("http://"))]
    targets: Final = [target for domain, target in routes if domain == host]
    _need(len(targets) == 1, _NO_WAY)
    name, port = _match(rf"({_SERVICE}):({_PORT})", targets[0], _NO_WAY).groups()

    proxy: Final = services[name]
    files: Final = _given(proxy, configs, "mode")
    settings: Final = files.pop(PROXY_SETTINGS)
    _need(proxy["image"].startswith(_PROXY) and proxy.get("command") in _PROXY_COMMANDS
          and _healthy(proxy, _PROXY_HEALTH) and _variables(proxy, {"TOKEN": ".*"}).keys() == {"TOKEN"}
          and all(_PROXY_SCRIPTS.get(path) == _sha256(content) for path, content in files.items()), _ANOTHER_PROXY)
    first, others = _proxied(settings, port)

    front: Final = services[first.split(":")[0]]
    passes: Final = _variables(front, _FRONT_VARIABLES)
    _need(passes.get("TLS_CERT_PATH") == f"/evidences/cert-{host}.pem" and _healthy(front, "CMD /phala-tail healthcheck")
          and [f"{mount}:ro" for mount in ingress["volumes"] if mount.endswith(":/evidences")]
          == [mount for mount in front["volumes"] if ":/evidences" in mount],
          "the service that answers for the host has a form this gateway does not know")
    server: Final = passes["UPSTREAM"].removeprefix("http://")
    _need(all(address == first or address == server and when in _PROXY_READS for address, when in others), _ANOTHER_PROXY)
    way: Final = [entries[0], name, first.split(":")[0], server.split(":")[0]]
    networks: Final = [set(services[each].get("networks") or ["default"]) for each in way]
    _need(len(set(way)) == len(way) and all(one & next_ for one, next_ in zip(networks, networks[1:])), _NO_WAY)
    return way, server.split(":")[1]


def _apart(services: Mapping[str, Any], way: list[str]) -> None:
    """Every service of the machine has a known form, and no other one has the name or the address of one on the way of a
    request. What the programs in the images do is not read."""
    # Without a name of its own, a container has the project's name, the service's and a number.
    numbered: Final = [head for head, _, number in (each.rpartition("-") for each in way) if number.isdigit()]
    for name, service in services.items():
        image, keys, mounts = next(form for form in _FORMS if service["image"].startswith(form[0]))
        _need(re.fullmatch(_SERVICE, name) and service.keys() <= keys
              and re.fullmatch(r"[A-Za-z0-9_.-]+@sha256:[0-9a-f]{64}" if image else _IMAGE, service["image"][len(image):])
              and all(re.fullmatch(mounts, mount) for mount in service.get("volumes") or [])
              and service.get("cap_add") in (None, ["SYSLOG"]) and service.get("ipc") in (None, "host")
              and service.get("devices") in (None, ["/dev/kmsg:/dev/kmsg:r"]),
              "a service of the machine has a form this gateway does not know")
        called, shares = service.get("container_name", name), service.get("network_mode", "service:")
        _need(re.fullmatch(_SERVICE, called) and (called == name or called not in way)
              and ("container_name" in service or not any(head.endswith(f"-{name}") for head in numbered))
              and isinstance(service.get("networks", []), list) and all(
                  isinstance(network, str) for network in service.get("networks", []))
              and re.fullmatch(rf"service:(?:{_SERVICE})?", shares) and shares.removeprefix("service:") not in way,
              "another service may answer to the server's name")


def _mounted(service: Mapping[str, Any], configs: Mapping[str, Any]) -> dict[str, str]:
    """The files of the start file that the model server gets, by their path in it."""
    mounts: Final = [_MOUNT.fullmatch(volume) for volume in service.get("volumes") or []]
    targets: Final = {mount[1]: mount[2] for mount in mounts if mount}
    _need(len(targets) == len(mounts) and targets.keys() <= _MOUNTS and targets.get("/hub") == ":ro",
          "the server has a mount this gateway does not know")
    files: Final = {path: _text(content) for path, content in _given(service, configs).items()}
    _need(all(map(_CONFIG.fullmatch, files)), "the server gets a file in a way this gateway does not know")
    return files


def _files_of(snapshot: str, listed: str) -> dict[str, Any]:
    repository: Final = snapshot.split("/")[2].removeprefix("models--").split("--")
    _need(len(repository) == 2 and all(repository), "the snapshot does not name one repository")
    lines: Final = listed.splitlines()
    _need(lines and all(re.fullmatch(r"[0-9a-f]{64}  [^\s/][^\s]*", line) for line in lines),
          "the list of files has a form this gateway does not know")
    return {"repository": "/".join(repository), "revision": snapshot.rsplit("/", 1)[1], "files": len(lines),
            "list_sha256": _sha256(listed)}


def start_file(app_compose: str, host: str, model: str) -> tuple[dict[str, Any], dict[str, str]]:
    """What the start file of ``host`` says of the files of ``model``, and each list by its SHA-256.

    ``model``: the name of the served model, then ``:`` and the name of an add-on where one is used. Raises
    ``NotStated``, or an error of its reader where the file is not a start file at all.
    """
    _need(len(app_compose) <= evidence.MAX_COMPOSE_CHARS, "the start file is larger than this gateway reads")
    app: Final = receipts.parse_json(app_compose.encode())
    scripts: Final = app.get("init_script") or []
    _need(app["runner"] == "docker-compose" and "pre_launch_script" not in app and all(
        _sha256(script) in INIT_SCRIPTS for script in ([scripts] if isinstance(scripts, str) else scripts)),
        "the machine runs something before its services that this gateway does not know")
    _need(OPERATOR_VALUES.issuperset(app.get("allowed_envs") or []),
          "the start file takes values this gateway does not know")
    compose: Final = _Yaml(app["docker_compose_file"]).get_single_data()
    _whole(compose)
    _need({key for key in compose if not key.startswith("x-")} <= {"services", "configs", "networks", "volumes", "name"},
          "the start file has a part this gateway does not know")
    services, configs = compose["services"], compose["configs"]
    _need(not any((compose.get("volumes") or {}).values())
          and all(network in (None, {}, {"internal": True}) for network in (compose.get("networks") or {}).values()),
          "the start file has a part this gateway does not know")
    name, _, add_on = model.partition(":")
    way, port = _way(services, configs, host)
    _apart(services, way)
    service: Final = services[way[-1]]
    _need(not any(name in _words(other) for each, other in services.items() if each != way[-1]),
          "another service has the model's name as well")
    _need(service.keys() <= _SERVER_KEYS | {"privileged"} and _healthy(service, _ASKS_READY),
          "the server's service has a form this gateway does not know")
    variables: Final = _variables(service, _VARIABLES)
    files: Final = _mounted(service, configs)
    _need(variables.get("HF_HUB_OFFLINE") == "1" and variables.get("SGLANG_LOGGING_CONFIG_PATH", CHECK) in files,
          "a service's environment is not one this gateway knows")
    _need(_sha256(files.get(CHECK, "")) in CHECK_SCRIPTS, "the check script is not one this gateway knows")

    entry: Final = _texts(service["entrypoint"])
    _need(len(entry) == 4 and entry[:2] == ["sh", "-ec"], "the server does not start in a form this gateway knows")
    start: Final = _match(_START, entry[2], "the server does not start in a form this gateway knows")
    checked: Final[dict[str, str]] = {}
    stated: Final[dict[str, dict[str, Any]]] = {}
    for step in start["checks"].split(" && "):
        listed, snapshot = step.split(" ")[2:]
        _need(snapshot not in checked, "one snapshot is checked with two lists")
        checked[snapshot] = files[listed]
        stated[snapshot] = _files_of(snapshot, files[listed])
    command: Final = (start["server"] or "").split() + _texts(service["command"])
    _need(command[:2] in (["sglang", "serve"], ["vllm", "serve"]), "the server is not one this gateway knows")
    before, options = _arguments(command[2:])
    _need(all(option in _WITH_PATHS or option in _OPTIONS and all(re.fullmatch(_OPTIONS[option], value) for value in values)
              for option, values in options.items()), "the server has an option this gateway does not know")
    _need(options[_NAME] == [name] and options["--port"] == [port] and all(
        template in files for template in options.get("--chat-template", [])),
        "the server's name, port or chat template is not the one in the start file")

    def loaded(path: str) -> dict[str, Any]:
        why: Final = "the server loads files that were not checked"
        snapshot: Final = _match(rf"({_SNAPSHOT})(?:/[A-Za-z0-9_-][A-Za-z0-9_.-]*)*", path, why)[1]
        _need(snapshot in stated, why)
        return stated[snapshot]
    main: Final = before + options.get(_MODEL, [])  # vLLM's is the first word, SGLang's an option
    _need(len(main) == 1 and bool(before) == (command[0] == "vllm"), "the start file does not name one model to load")
    add_ons: Final = [value.partition("=") for value in options.get(_ADD_ONS, [])]
    _need(len(add_ons) <= 32, "the server loads more add-ons than this gateway reads")
    _need(not add_on or add_on in [each for each, _, _ in add_ons], "the server does not load the add-on of this model")
    also: Final = [{"as": "draft model", **loaded(path)} for path in options.get(_DRAFT, [])] + [
        {"as": f"add-on {each}", **loaded(path)} for each, _, path in add_ons]
    return ({"state": CHECKED, "model": model, **loaded(main[0]), "compose_hash": _sha256(app_compose), "also": also},
            {_sha256(text): text for text in checked.values()})


# --- the record -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Machine:
    host: str
    model: str
    quote: bytes
    report_data: bytes
    evidence: Mapping[str, Any]


def _without(state: str, reason: str) -> dict[str, Any]:
    return {"state": state, "reason": reason}


def _machine(body: bytes) -> _Machine | None:
    """The machine of a session record; None for the record of another kind of upstream."""
    record: Final = receipts.parse_json(body)
    if record["verifier_id"] != VERIFIER:
        return None
    served: Final = receipts.parse_json(base64.b64decode(record["evidence"]["data"].partition(";base64,")[2]))
    [binding] = record["channel_binding"]
    host: Final = _match(r"https://([a-z0-9.-]+)", binding["origin"], "the record names no TLS key of one host")[1]
    _need(binding["type"] == "tls_spki_sha256", "the record names no TLS key of one host")
    bound: Final = hashlib.sha256(bytes.fromhex(served["signing_address"].removeprefix("0x"))
                                  + bytes.fromhex(binding["spki_sha256"])).digest()
    return _Machine(host, record["claims"]["extra"]["canonical_model_id"], bytes.fromhex(served["intel_quote"]),
                    bound + bytes.fromhex(served["request_nonce"]), served)


def _measured(machine: _Machine, registers: Mapping[str, str]) -> tuple[str, str]:
    """The start file and the OS image that the verified registers show this machine started from."""
    info: Final = machine.evidence["info"]["tcb_info"]
    events: Final = evidence._measured_events(info, registers)
    app_compose: Final = info["app_compose"]
    evidence._same("the start file is not the measured one", hashlib.sha256(app_compose.encode()).digest(),
                   events["compose-hash"])
    return app_compose, evidence._os_image(machine.evidence, events, registers)


def _stated(machine: _Machine, app_compose: str, os_image: str) -> tuple[dict[str, Any], dict[str, str]]:
    _need(os_image in OS_IMAGES, "the machine's system is not one this gateway knows")
    return start_file(app_compose, machine.host, machine.model)


async def read(body: bytes, now: float, collateral: Any = None) -> tuple[dict[str, Any], dict[str, str]]:
    """``model_files`` for the session record ``body``, whose hash is known to be its id, and the lists it names."""
    state = NOT_VERIFIED
    try:
        machine: Final = await asyncio.to_thread(_machine, body)
        if machine is None:
            return _without(NOT_IN_RECORD, "the record of this kind of upstream says nothing of the model's files"), {}
        quote: Final = await receipts.check_quote(machine.quote, machine.report_data, now, collateral)
        if quote.outcome == receipts.QUOTE_UNCHECKED:
            return _without(NOT_CHECKED, "the quote could not be checked now"), {}
        if quote.outcome != receipts.QUOTE_VERIFIED or quote.registers is None:
            return _without(NOT_VERIFIED, "the TCB status of the machine is not one this gateway accepts" if
                            quote.outcome == receipts.QUOTE_TCB_REFUSED else
                            "the quote does not verify, or not for the TLS key the record names"), {}
        measured: Final = await asyncio.to_thread(_measured, machine, quote.registers)
        state = NOT_STATED
        return await asyncio.to_thread(_stated, machine, *measured)
    except (NotStated, evidence.Contradiction, evidence.Incomplete) as reason:
        return _without(state, str(reason)), {}
    except (LookupError, TypeError, ValueError, AttributeError, RecursionError, yaml.YAMLError):
        return _without(state, f"the {'evidence' if state == NOT_VERIFIED else 'start file'} has a form this gateway "
                               "does not know"), {}


# --- the results kept -----------------------------------------------------------------------------------------

_PENDING: Final = _without(NOT_CHECKED, "the check has not finished: ask again with a later answer, or check the record")


class Records:
    """The result for each session of ``host``, found once in the background and kept."""

    def __init__(self, host: str, fetch: Callable[[str], Awaitable[tuple[int, bytes]]] | None = None,
                 check: Callable[[bytes, float], Awaitable[tuple[dict[str, Any], Any]]] = read,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._host: Final = host
        self._fetch: Final = fetch
        self._check: Final = check
        self._clock: Final = clock
        self._kept: Final[dict[str, tuple[dict[str, Any], float]]] = {}  # and when it may be tried again
        self._running: Final[set[str]] = set()

    def clear(self) -> None:
        self._kept.clear()
        self._running.clear()

    def read(self, session_id: str) -> dict[str, Any]:
        """The result that is there now. It never waits: without one, a check starts for the next who asks."""
        found, again = self._kept.get(session_id, (_PENDING, 0.0))
        if session_id not in self._running and len(self._running) < CONCURRENCY and self._clock() >= again:
            self._running.add(session_id)
            if not receipts._in_background(lambda: self._run(session_id)):
                self._running.discard(session_id)
        return found

    async def _run(self, session_id: str) -> None:
        try:
            try:
                found = await asyncio.wait_for(self._find(session_id), SECONDS)
            except Exception as error:  # noqa: BLE001 -- says nothing of the record
                found = _without(NOT_CHECKED, f"the check failed ({type(error).__name__})")
            self._kept.pop(session_id, None)
            while len(self._kept) >= receipts.MAX_SESSIONS:
                del self._kept[next(iter(self._kept))]
            # The id is a hash of the record, so what its evidence says holds for good.
            self._kept[session_id] = found, self._clock() + RETRY_AFTER if found["state"] == NOT_CHECKED else float("inf")
            _log.info("model files of session %s at %s: %s%s", session_id, self._host, found["state"],
                      f" ({found['reason']})" if "reason" in found else "")
        finally:
            self._running.discard(session_id)

    async def _find(self, session_id: str) -> dict[str, Any]:
        status, body = await (self._fetch(session_id) if self._fetch else receipts.fetch_session(session_id, self._host))
        if status != 200:
            return _without(NOT_CHECKED, "the session record could not be read")
        if (await asyncio.to_thread(receipts.check_session, session_id, body)).outcome != receipts.SESSION_MATCHES:
            return _without(NOT_CHECKED, "the served record is not the one the receipt names")
        found, _ = await self._check(body, time.time())
        return found


_records: Final = {host: Records(host) for host in receipts.HOSTS}


def records(host: str) -> Records:
    return _records[host]


def for_receipt(found: dict[str, Any], receipt: Mapping[str, Any] | None) -> dict[str, Any]:
    """``found``, for an answer whose verified receipt names the record. The model the request asked for and the one that
    served it, which the receipt both names, have to be the record's."""
    if found["state"] != CHECKED:
        return found
    stated: Final = dict(receipt or {})
    served: Final = [event.get("model_id") for event in receipts._events(stated, "upstream.verified")]
    model: Final = found["model"].lower()
    if len(served) != 1 or str(served[0]).lower() != model:
        return _without(NOT_STATED, "the receipt names another model than the record")
    if str(stated.get("model")).lower() != model:
        return _without(NOT_STATED, "the receipt is for a request for another model than the record's")
    return found
