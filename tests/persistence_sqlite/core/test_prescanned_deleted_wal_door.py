"""启动预扫描的存储层正门：persistence_assembly.prescanned_deleted_wal_generations。

合并官方上游后，后端里的预扫描函数仍从已被上游删除的 ``hermes_state_errors`` 取常量，
多配置档案启动预热一调用就抛 ModuleNotFoundError。本用例从正门真调用一次，
证明取值路径可用、豁免只在 with 块内有效。

Contract:
  Preconditions: 独立临时目录下的 state.db 路径
  Postconditions: 块内该路径在预扫描集合中、块外不在；空列表不报错
"""

from __future__ import annotations

import persistence_assembly
from persistence.sqlite._state import dbfile


def test_prescan_door_registers_paths_only_inside_the_block(tmp_path):
    state_db = str(tmp_path / "state.db")
    with persistence_assembly.prescanned_deleted_wal_generations([state_db]):
        assert state_db in dbfile._PRESCANNED_PATHS
    assert state_db not in dbfile._PRESCANNED_PATHS


def test_prescan_door_accepts_an_empty_batch():
    with persistence_assembly.prescanned_deleted_wal_generations([]):
        pass
    assert not dbfile._PRESCANNED_PATHS
