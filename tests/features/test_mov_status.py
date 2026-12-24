# Copyright 2026 Nathan Young
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections import deque

import pytest

from pioemu import State, clock_cycles_reached, emulate


@pytest.mark.parametrize(
    "opcode, status_sel, status_n, expected_x_register",
    [
        pytest.param(0xA025, 0, 0, 0, id="TX level 2 < 0"),
        pytest.param(0xA025, 0, 2, 0, id="TX level 2 < 2"),
        pytest.param(0xA025, 0, 3, 0xFFFF_FFFF, id="TX level 2 < 3"),
        pytest.param(0xA025, 0, 15, 0xFFFF_FFFF, id="TX level 2 < 15"),
        pytest.param(0xA025, 1, 3, 0, id="RX level 3 < 3"),
        pytest.param(0xA025, 1, 4, 0xFFFF_FFFF, id="RX level 3 < 4"),
        pytest.param(0xA02D, 0, 2, 0xFFFF_FFFF, id="inverted, TX level 2 < 2"),
        pytest.param(0xA02D, 0, 3, 0, id="inverted, TX level 2 < 3"),
    ],
)
def test_mov_x_status(
    opcode: int, status_sel: int, status_n: int, expected_x_register: int
):
    _, new_state = next(
        emulate(
            [opcode],
            initial_state=State(
                x_register=108,
                transmit_fifo=deque([1, 2]),
                receive_fifo=deque([3, 4, 5]),
            ),
            stop_when=clock_cycles_reached(1),
            status_sel=status_sel,
            status_n=status_n,
        )
    )

    assert new_state.x_register == expected_x_register


def test_status_follows_fifo_level():
    opcodes = [
        0x80A0,  # pull block
        0xA025,  # mov x, status
        0x80A0,  # pull block
        0xA045,  # mov y, status
    ]

    *_, (_, new_state) = emulate(
        opcodes,
        initial_state=State(transmit_fifo=deque([1, 2])),
        stop_when=clock_cycles_reached(4),
        status_n=1,
    )

    assert new_state.x_register == 0
    assert new_state.y_register == 0xFFFF_FFFF


@pytest.mark.parametrize(
    "name, value",
    [("status_sel", -1), ("status_sel", 2), ("status_n", -1), ("status_n", 16)],
)
def test_invalid_status_settings(name: str, value: int):
    with pytest.raises(ValueError, match=name):
        next(emulate([0xA025], stop_when=clock_cycles_reached(1), **{name: value}))
