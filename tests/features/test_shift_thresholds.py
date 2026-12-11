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

from ..opcodes import Opcodes
from ..support import instruction_param


# fmt: off
@pytest.mark.parametrize(
    "opcode, initial_state, expected_state",
    [
        instruction_param(
            "jmp !osre when below pull threshold",
            0x00E0,
            State(output_shift_register=ShiftRegister(5, 7)),
            State(output_shift_register=ShiftRegister(5, 7)),
            expected_program_counter=0,
        ),

        instruction_param(
            "jmp !osre when pull threshold reached",
            0x00E0,
            State(output_shift_register=ShiftRegister(5, 8)),
            State(output_shift_register=ShiftRegister(5, 8)),
        ),

        instruction_param(
            "jmp !osre when pull threshold exceeded",
            0x00E0,
            State(output_shift_register=ShiftRegister(5, 32)),
            State(output_shift_register=ShiftRegister(5, 32)),
        ),

        instruction_param(
            "pull ifempty when below pull threshold",
            0x80E0,
            State(transmit_fifo=deque([1]), output_shift_register=ShiftRegister(5, 7)),
            State(transmit_fifo=deque([1]), output_shift_register=ShiftRegister(5, 7)),
        ),

        instruction_param(
            "pull ifempty when pull threshold reached",
            0x80E0,
            State(transmit_fifo=deque([1]), output_shift_register=ShiftRegister(5, 8)),
            State(transmit_fifo=deque(), output_shift_register=ShiftRegister(1, 0)),
        ),

        instruction_param(
            "pull ifempty when pull threshold exceeded",
            0x80E0,
            State(transmit_fifo=deque([1]), output_shift_register=ShiftRegister(5, 9)),
            State(transmit_fifo=deque(), output_shift_register=ShiftRegister(1, 0)),
        ),

        instruction_param(
            "push iffull when below push threshold",
            0x8060,
            State(input_shift_register=ShiftRegister(5, 15)),
            State(input_shift_register=ShiftRegister(5, 15)),
        ),

        instruction_param(
            "push iffull when push threshold reached",
            0x8060,
            State(input_shift_register=ShiftRegister(5, 16)),
            State(receive_fifo=deque([5]), input_shift_register=ShiftRegister(0, 0)),
        ),

        instruction_param(
            "push iffull when push threshold exceeded",
            0x8060,
            State(input_shift_register=ShiftRegister(5, 17)),
            State(receive_fifo=deque([5]), input_shift_register=ShiftRegister(0, 0)),
        ),
    ]
)
# fmt: on
def test_shift_thresholds(opcode: int, initial_state: State, expected_state: State):
    _, new_state = next(
        emulate(
            [opcode, Opcodes.nop()],
            initial_state=initial_state,
            stop_when=clock_cycles_reached(1),
            pull_threshold=8,
            push_threshold=16,
        )
    )

    assert new_state == expected_state
