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

from pioemu import ShiftRegister, State, clock_cycles_reached, emulate


@pytest.mark.parametrize(
    "opcode, fifo_join_tx, fifo_join_rx, word_count, expected_word_count, stalls",
    [
        pytest.param(0x8020, False, False, 3, 4, False, id="push block, separate"),
        pytest.param(0x8020, False, False, 4, 4, True, id="push block, separate full"),
        pytest.param(0x8020, False, True, 7, 8, False, id="push block, joined"),
        pytest.param(0x8020, False, True, 8, 8, True, id="push block, joined full"),
        pytest.param(0x8020, True, False, 0, 0, True, id="push block, unavailable"),
        pytest.param(0x8020, True, True, 0, 0, True, id="push block, both joined"),
        pytest.param(0x8000, False, True, 7, 8, False, id="push noblock, joined"),
        pytest.param(0x8000, False, True, 8, 8, False, id="push noblock, joined full"),
        pytest.param(0x8000, True, False, 0, 0, False, id="push noblock, unavailable"),
    ],
)
def test_push(
    opcode: int,
    fifo_join_tx: bool,
    fifo_join_rx: bool,
    word_count: int,
    expected_word_count: int,
    stalls: bool,
):
    initial_state = State(
        input_shift_register=ShiftRegister(108, 32),
        receive_fifo=deque(range(word_count)),
    )

    _, new_state = next(
        emulate(
            [opcode, 0xA042],
            initial_state=initial_state,
            stop_when=clock_cycles_reached(1),
            fifo_join_tx=fifo_join_tx,
            fifo_join_rx=fifo_join_rx,
        )
    )

    assert len(new_state.receive_fifo) == expected_word_count
    assert new_state.program_counter == (0 if stalls else 1)

    if stalls:
        assert new_state.input_shift_register == ShiftRegister(108, 32)
    else:
        assert new_state.input_shift_register == ShiftRegister(0, 0)


@pytest.mark.parametrize(
    "fifo_join_tx, fifo_join_rx, expected_word_count",
    [(False, False, 4), (False, True, 8), (True, False, 0), (True, True, 0)],
)
def test_auto_push_until_full(
    fifo_join_tx: bool, fifo_join_rx: bool, expected_word_count: int
):
    *_, (_, new_state) = emulate(
        [0x4020],  # in x, 32
        initial_state=State(x_register=72),
        stop_when=clock_cycles_reached(12),
        auto_push=True,
        fifo_join_tx=fifo_join_tx,
        fifo_join_rx=fifo_join_rx,
    )

    assert new_state.receive_fifo == deque([72] * expected_word_count)


def test_pull_from_joined_fifo():
    *_, (_, new_state) = emulate(
        [0x80A0],  # pull block
        initial_state=State(transmit_fifo=deque(range(8))),
        stop_when=clock_cycles_reached(8),
        fifo_join_tx=True,
    )

    assert new_state.output_shift_register == ShiftRegister(7, 0)
    assert not new_state.transmit_fifo


@pytest.mark.parametrize(
    "initial_state, join",
    [
        (State(receive_fifo=deque([1])), "fifo_join_tx"),
        (State(transmit_fifo=deque([1])), "fifo_join_rx"),
    ],
)
def test_contents_of_unavailable_fifo(initial_state: State, join: str):
    with pytest.raises(ValueError, match=join):
        next(
            emulate(
                [0xA042],
                initial_state=initial_state,
                stop_when=clock_cycles_reached(1),
                **{join: True},
            )
        )
