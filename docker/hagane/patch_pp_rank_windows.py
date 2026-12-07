"""hagane patch for LMCache 0.5.9 (after patch_pp_rank_layouts.py): per-kv-rank object groups in lookups.

With pipeline parallelism the stages can have different object groups: on Qwen4 + DFlash2 only the last
stage holds the drafter's sliding-window group. The lookup builds its key rows from one model-wide
attention descriptor (the first registration's groups), so it never checks the groups that only some
stages have. vLLM leaves the drafter's blocks null for some chunks (LMCache then skips storing them),
so a lookup could promise a hit whose last chunk the drafter stage does not have; that stage's retrieve
then fails with "Some keys not found during retrieve!" and the request errors (or recomputes).

This patch records each kv rank's own per-group windows (when the rank first stores, saved next to
HAGANE_LMCACHE_RANK_LAYOUT_FILE so lookups right after a restart have them) and, in
ipc_key_to_grouped_object_keys:
  * skips rows for object groups a rank does not have, and
  * adds rows for the groups only that rank has, with that rank's layout and window,
so the hit length stops at the last chunk every stage can serve.

Usage: python3 patch_pp_rank_windows.py <site-packages>/lmcache
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
api = root / "v1/distributed/api.py"
ldt = root / "v1/multiprocess/modules/lmcache_driven_transfer.py"
MARK = "hagane patch (patch_pp_rank_windows.py)"


def edit(path, pairs):
    s = path.read_text()
    if MARK in s:
        print(f"{path.name}: already patched")
        return
    for old, new in pairs:
        if s.count(old) != 1:
            sys.exit(f"{path.name}: anchor found {s.count(old)} times:\n{old}")
        s = s.replace(old, new)
    path.write_text(s)
    print(f"{path.name}: patched")


edit(api, [
    (
        '_RANK_LAYOUT_FILE = __import__("os").environ.get("HAGANE_LMCACHE_RANK_LAYOUT_FILE", "")\n',
        '_RANK_LAYOUT_FILE = __import__("os").environ.get("HAGANE_LMCACHE_RANK_LAYOUT_FILE", "")\n'
        f'# {MARK}: each kv rank\'s own per-object-group windows (-1 = full attention),\n'
        '# keyed by (model_name, world_size, kv_rank); saved beside the layout file.\n'
        '_RANK_WINDOWS: dict[tuple[str, int, int], list[int]] = {}\n'
        '_RANK_WINDOWS_FILE = (_RANK_LAYOUT_FILE + ".windows.json") if _RANK_LAYOUT_FILE else ""\n',
    ),
    (
        "\n\n_rank_layouts_load()\n",
        "\n\n_rank_layouts_load()\n\n\n"
        "def _rank_windows_load() -> None:\n"
        "    import json, os\n"
        "    if not _RANK_WINDOWS_FILE or not os.path.exists(_RANK_WINDOWS_FILE):\n"
        "        return\n"
        "    try:\n"
        "        for e in json.load(open(_RANK_WINDOWS_FILE)):\n"
        '            _RANK_WINDOWS[(e["model"], e["world"], e["rank"])] = [int(w) for w in e["windows"]]\n'
        "    except Exception as exc:  # never block startup on this file\n"
        '        print(f"hagane patch: ignoring unreadable {_RANK_WINDOWS_FILE}: {exc!r}")\n'
        "\n\n"
        "def set_rank_windows(model_name: str, world_size: int, kv_rank: int, windows: list[int]) -> None:\n"
        f'    """Record one kv rank\'s own per-object-group windows ({MARK})."""\n'
        "    import json, os\n"
        "    windows = [int(w) for w in windows]\n"
        "    if _RANK_WINDOWS.get((model_name, world_size, kv_rank)) == windows:\n"
        "        return\n"
        "    _RANK_WINDOWS[(model_name, world_size, kv_rank)] = windows\n"
        "    if not _RANK_WINDOWS_FILE:\n"
        "        return\n"
        "    try:\n"
        '        rows = [{"model": m, "world": w, "rank": r, "windows": v}\n'
        "                for (m, w, r), v in sorted(_RANK_WINDOWS.items())]\n"
        '        tmp = _RANK_WINDOWS_FILE + ".tmp"\n'
        '        with open(tmp, "w") as fh:\n'
        "            json.dump(rows, fh, indent=1)\n"
        "        os.replace(tmp, _RANK_WINDOWS_FILE)\n"
        "    except Exception as exc:\n"
        '        print(f"hagane patch: could not save {_RANK_WINDOWS_FILE}: {exc!r}")\n'
        "\n\n"
        "_rank_windows_load()\n",
    ),
    (
        "        for kv_rank in _lookup_kv_ranks(\n"
        "            ipc_key,\n"
        "            shard_replication_desc.tp_replicas(object_group_id),\n"
        "            shard_replication_desc.dcp_shards(object_group_id),\n"
        "        ):\n"
        "            rows.append(\n",
        "        for kv_rank in _lookup_kv_ranks(\n"
        "            ipc_key,\n"
        "            shard_replication_desc.tp_replicas(object_group_id),\n"
        "            shard_replication_desc.dcp_shards(object_group_id),\n"
        "        ):\n"
        f"            # {MARK}: no row for a group this rank does not have.\n"
        "            _own = _RANK_WINDOWS.get((ipc_key.model_name, ipc_key.world_size, kv_rank))\n"
        "            if _own is not None and object_group_id >= len(_own):\n"
        "                continue\n"
        "            rows.append(\n",
    ),
    (
        "                    num_kv_readers=num_kv_readers,\n"
        "                )\n"
        "            )\n"
        "    return rows\n",
        "                    num_kv_readers=num_kv_readers,\n"
        "                )\n"
        "            )\n"
        f"    # {MARK}: rows for groups only some ranks have (full chunks of a lookup\n"
        "    # over every registered group), each with that rank's layout and window.\n"
        "    if chunk_size is None and list(object_group_ids) == list(range(attn_desc.num_object_groups)):\n"
        "        for kv_rank in _lookup_kv_ranks(\n"
        "            ipc_key,\n"
        "            shard_replication_desc.tp_replicas(0),\n"
        "            shard_replication_desc.dcp_shards(0),\n"
        "        ):\n"
        "            _own = _RANK_WINDOWS.get((ipc_key.model_name, ipc_key.world_size, kv_rank))\n"
        "            if not _own:\n"
        "                continue\n"
        "            for gid in range(attn_desc.num_object_groups, len(_own)):\n"
        "                _lay = _RANK_LAYOUT_OVERRIDES.get(\n"
        "                    (ipc_key.model_name, ipc_key.world_size, kv_rank, gid, False)\n"
        "                )\n"
        "                if _lay is None:\n"
        "                    continue\n"
        "                rows.append(\n"
        "                    GroupedObjectKeys(\n"
        "                        keys=[\n"
        "                            ObjectKey(\n"
        "                                chunk_hash=chunk_hash,\n"
        "                                model_name=ipc_key.model_name,\n"
        "                                kv_rank=kv_rank,\n"
        "                                object_group_id=gid,\n"
        "                                cache_salt=ipc_key.cache_salt,\n"
        "                                extra_attributes=extra_attributes,\n"
        "                                tags=tags,\n"
        "                            )\n"
        "                            for chunk_hash in chunk_hashes\n"
        "                        ],\n"
        "                        object_group_id=gid,\n"
        "                        layout_desc=_lay,\n"
        "                        sliding_window_size=_own[gid],\n"
        "                        num_kv_readers=1,\n"
        "                    )\n"
        "                )\n"
        "    return rows\n",
    ),
])

edit(ldt, [
    (
        "            _seen.add(instance_id)\n",
        "            _seen.add(instance_id)\n"
        f"            # {MARK}: and its own per-group windows, for lookups.\n"
        "            try:\n"
        "                from lmcache.v1.distributed.api import set_rank_windows\n"
        "                set_rank_windows(\n"
        "                    model_name, key.world_size, _rank,\n"
        "                    list(cache_context.kv_layer_groups_manager.get_attn_desc().num_chunks_in_sw),\n"
        "                )\n"
        "            except Exception as _hg_exc:\n"
        '                logger.warning("hagane patch: rank windows not recorded: %r", _hg_exc)\n',
    ),
])
