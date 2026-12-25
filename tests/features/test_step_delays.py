# Copyright 2021, 2025 Nathan Young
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
from dataclasses import replace
from typing import List

import pytest

from pioemu import ShiftRegister, State, clock_cycles_reached, emulate

NOP = 0xA042


def emulate_states(opcodes: List[int], clock_cycles: int, **kwargs) -> List[State]:
    """Returns the state after each step."""

    return [
        after
        for _, after in emulate(
            opcodes, stop_when=clock_cycles_reached(clock_cycles), **kwargs
        )
    ]


def test_each_delay_cycle_is_a_step():
    states = emulate_states([0xE322, NOP], 5, step_delays=True)  # set x, 2 [3]

    assert [state.clock for state in states] == [1, 2, 3, 4, 5]
    assert [state.delay_cycles for state in states] == [3, 2, 1, 0, 0]
    assert [state.program_counter for state in states] == [1, 1, 1, 1, 0]
    assert all(state.x_register == 2 for state in states)


def test_delay_cycles_are_part_of_the_instruction_by_default():
    states = emulate_states([0xE322, NOP], 5)  # set x, 2 [3]

    assert [state.clock for state in states] == [4, 5]
    assert all(state.delay_cycles == 0 for state in states)


def test_stalled_instruction_is_not_delayed_until_it_completes():
    states = emulate_states(
        [0x22A0, NOP],  # wait 1 pin 0 [2]
        5,
        input_source=lambda clock: int(clock >= 2),
        step_delays=True,
    )

    assert [state.delay_cycles for state in states] == [0, 0, 2, 1, 0]
    assert [state.program_counter for state in states] == [0, 0, 1, 1, 1]


def test_both_exec_and_supplied_instruction_are_delayed():
    states = emulate_states(
        [0xA181, NOP],  # mov exec, x [1]
        5,
        initial_state=State(x_register=0xE145),  # set y, 5 [1]
        step_delays=True,
    )

    assert [state.delay_cycles for state in states] == [1, 0, 1, 0, 0]
    assert [state.y_register for state in states] == [0, 0, 5, 5, 5]


def test_auto_pull_refills_during_delay_cycles():
    transmit_fifo: deque = deque()

    def input_source(state: State) -> int:
        if state.clock == 2:
            state.transmit_fifo.append(0x1234)
        return 0

    states = emulate_states(
        [0xA442],  # nop [4]
        5,
        initial_state=State(transmit_fifo=transmit_fifo),
        input_source=input_source,
        auto_pull=True,
        step_delays=True,
    )

    assert [state.output_shift_register.counter for state in states] == [
        32,
        32,
        0,
        0,
        0,
    ]
    assert states[2].output_shift_register == ShiftRegister(0x1234, 0)
    assert not states[2].transmit_fifo


@pytest.mark.parametrize("bit_count, refilled_at", [(8, 1), (9, 2)])
def test_postponed_refill_takes_place_during_first_delay_cycle(
    bit_count: int, refilled_at: int
):
    states = emulate_states(
        [0x6260 | bit_count],  # out null, bit_count [2]
        3,
        initial_state=State(
            output_shift_register=ShiftRegister(0xFFFF, 0),
            transmit_fifo=deque([0x1234]),
        ),
        auto_pull=True,
        pull_threshold=8,
        step_delays=True,
    )

    assert [len(state.transmit_fifo) for state in states] == [
        int(state.clock < refilled_at) for state in states
    ]


def test_osr_is_not_refilled_during_delay_cycles_without_auto_pull():
    states = emulate_states(
        [0xA242],  # nop [2]
        3,
        initial_state=State(transmit_fifo=deque([1])),
        step_delays=True,
    )

    assert all(len(state.transmit_fifo) == 1 for state in states)


def test_input_source_is_invoked_for_each_delay_cycle():
    states = emulate_states(
        [0xA342],  # nop [3]
        4,
        input_source=lambda clock: clock,
        step_delays=True,
    )

    assert [state.pin_values for state in states] == [0, 1, 2, 3]


def test_irq_flags_during_delay_cycles():
    def irq_source(state: State) -> int:
        return state.irq_flags | (0b10 if state.clock == 2 else 0)

    states = emulate_states(
        [0xC300, NOP],  # irq set 0 [3]
        4,
        irq_source=irq_source,
        step_delays=True,
    )

    assert [state.irq_flags for state in states] == [0b01, 0b01, 0b11, 0b11]


@pytest.mark.parametrize(
    "slow_clock, expected_delay_cycles",
    [(False, [0, 0, 0, 2, 1, 0]), (True, [0, 0, 0, 1, 0, 0])],
)
def test_delay_cycles_of_irq_wait(slow_clock: bool, expected_delay_cycles: List[int]):
    states = emulate_states(
        [0xC220, NOP, NOP, NOP],  # irq wait 0 [2]
        6,
        irq_source=lambda state: 0 if state.clock == 3 else state.irq_flags,
        slow_clock=slow_clock,
        step_delays=True,
    )

    assert [state.clock for state in states] == [1, 2, 3, 4, 5, 6]
    assert [state.delay_cycles for state in states] == expected_delay_cycles


def test_stop_condition_is_checked_for_each_delay_cycle():
    received = []

    def stop_when(opcode: int, state: State) -> bool:
        received.append((opcode, state.delay_cycles))
        return state.clock == 3

    states = [
        after
        for _, after in emulate(
            [0xE322, NOP], stop_when=stop_when, step_delays=True  # set x, 2 [3]
        )
    ]

    assert states[-1].clock == 3
    assert received == [(0xE322, 0), (NOP, 3), (NOP, 2), (NOP, 1)]


def test_emulation_continues_within_delay_cycles():
    initial_state = State(clock=2, program_counter=1, delay_cycles=2)

    states = emulate_states(
        [NOP, 0xE021],  # set x, 1
        5,
        initial_state=initial_state,
        step_delays=True,
    )

    assert states[:2] == [
        replace(initial_state, clock=3, delay_cycles=1),
        replace(initial_state, clock=4, delay_cycles=0),
    ]
    assert states[2].x_register == 1


def test_input_delay_with_delay_cycles():
    program = [0x4101, 0x4001]  # in pins, 1 [1] / in pins, 1

    def final_state(step_delays: bool) -> State:
        return emulate_states(
            program,
            12,
            input_source=lambda clock: clock >> 1 & 1,
            input_delay=True,
            step_delays=step_delays,
        )[-1]

    assert final_state(True) == final_state(False)
