# Copyright 2021, 2022, 2023, 2024, 2025 Nathan Young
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
from dataclasses import FrozenInstanceError
from typing import List

import pytest

from pioemu import State, clock_cycles_reached, emulate
from pioemu.state_machine import StateMachine
from pioemu.state_machine_config import StateMachineConfig


def step(machine: StateMachine) -> State:
    machine.begin_step()
    assert machine.complete_step()

    return machine.state


def test_steps_match_emulate():
    opcodes = [0x80A0, 0x6101, 0x0041]  # pull block / out pins, 1 [1] / jmp x--, 1
    initial_state = State(x_register=3, transmit_fifo=deque([0b1010]))

    machine = StateMachine(
        opcodes,
        StateMachineConfig(out_base=2, out_count=1),
        initial_state=initial_state,
    )

    for _, expected_state in emulate(
        opcodes,
        initial_state=initial_state,
        out_base=2,
        out_count=1,
        stop_when=clock_cycles_reached(12),
    ):
        assert step(machine) == expected_state


def test_next_opcode():
    machine = StateMachine([0xE021, 0xA042], StateMachineConfig())  # set x, 1 and nop

    assert machine.next_opcode == 0xE021
    step(machine)
    assert machine.next_opcode == 0xA042


def test_stalled():
    transmit_fifo: deque = deque()
    machine = StateMachine(
        [0x80A0, 0xA042],  # pull block and nop
        StateMachineConfig(),
        initial_state=State(transmit_fifo=transmit_fifo),
    )

    assert step(machine).program_counter == 0
    assert machine.stalled

    transmit_fifo.append(1)

    assert step(machine).program_counter == 1
    assert not machine.stalled


def test_begin_step_reads_inputs_before_execution():
    machine = StateMachine(
        [0xA020],  # mov x, pins
        StateMachineConfig(),
        input_source=lambda state: 0b101,
    )

    machine.begin_step()
    assert (machine.state.pin_values, machine.state.x_register) == (0b101, 0)

    machine.complete_step()
    assert (machine.state.clock, machine.state.x_register) == (1, 0b101)


def test_begin_step_reports_end_of_irq_wait_with_slow_clock():
    flags = [0b1, 0b0]
    machine = StateMachine(
        [0xC020, 0xE021],  # irq wait 0 and set x, 1
        StateMachineConfig(),
        irq_source=lambda state: flags[state.clock - 1] if state.clock else 0,
        slow_clock=True,
    )
    step(machine)  # Sets the flag

    assert not machine.begin_step()
    machine.complete_step()
    assert machine.begin_step()
    assert machine.next_opcode == 0xE021


def test_unsupported_instruction_has_no_effect():
    machine = StateMachine(
        [0xE0A0], StateMachineConfig()
    )  # Reserved destination of SET

    machine.begin_step()

    assert not machine.complete_step()
    assert machine.state == State()


@pytest.mark.parametrize(
    "name, value",
    [
        ("pull_threshold", 0),
        ("push_threshold", 33),
        ("in_base", 32),
        ("out_base", -1),
        ("out_count", 33),
        ("set_base", 32),
        ("set_count", 6),
        ("side_set_count", 6),
        ("status_sel", 2),
        ("status_n", 16),
        ("start", 32),
        ("clock_divider", 0.5),
        ("clock_divider", 65537),
    ],
)
def test_validation_of_config(name: str, value: int):
    with pytest.raises(ValueError, match=f"'{name}'"):
        StateMachineConfig(**{name: value})


def test_config_is_immutable():
    with pytest.raises(FrozenInstanceError):
        StateMachineConfig().in_base = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    "config, depth",
    [
        (StateMachineConfig(), 4),
        (StateMachineConfig(fifo_join_rx=True), 8),
        (StateMachineConfig(fifo_join_tx=True), 0),
        (StateMachineConfig(fifo_join_tx=True, fifo_join_rx=True), 0),
    ],
)
def test_receive_fifo_depth(config: StateMachineConfig, depth: int):
    assert config.receive_fifo_depth == depth


@pytest.mark.parametrize(
    "clock_divider, expected_cycles",
    [  # Measured on the RP2040
        (1, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        (2, [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]),
        (1.5, [0, 1, 2, 4, 5, 7, 8, 10, 11, 13]),
        (2.5, [0, 2, 4, 7, 9, 12, 14, 17, 19, 22]),
        (1.25, [0, 1, 2, 3, 4, 6, 7, 8, 9, 11]),
        (1 + 255 / 256, [0, 1, 2, 4, 6, 8, 10, 12, 14, 16]),
        (3 + 200 / 256, [0, 3, 6, 10, 14, 18, 21, 25, 29, 33]),
        (25.3, [0, 25, 50, 75, 100, 126, 151, 176, 202, 227]),
    ],
)
def test_clock_divider(clock_divider: float, expected_cycles: List[int]):
    config = StateMachineConfig(clock_divider=clock_divider)

    clocked = [clock for clock in range(300) if config.is_clocked(clock)]

    assert clocked[:10] == expected_cycles


def test_largest_clock_divider():
    config = StateMachineConfig(clock_divider=65536)

    assert [n for n in (0, 1, 65535, 65536, 131072) if config.is_clocked(n)] == [
        0,
        65536,
        131072,
    ]
