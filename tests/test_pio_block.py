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
from dataclasses import replace
from typing import List

import pytest

from pioemu import (
    Activity,
    BlockCycle,
    BlockState,
    EmulationError,
    PioBlock,
    State,
    StateMachineConfig,
    clock_cycles_reached,
    emulate,
)

NOP = 0xA042


def run(block: PioBlock, clock_cycles: int) -> List[BlockCycle]:
    return [block.step() for _ in range(clock_cycles)]


def test_state_machine_matches_emulate():
    opcodes = [0x80A0, 0x6101, 0xE181, 0x4001, 0x0042]
    # pull block / out pins, 1 [1] / set pindirs, 1 [1] / in pins, 1 / jmp x--, 2
    state = State(x_register=3, transmit_fifo=deque([0b1]))
    block = PioBlock(
        opcodes,
        [StateMachineConfig()],
        initial_state=BlockState(state_machines={0: state}),
    )

    for _, expected_state in emulate(
        opcodes,
        initial_state=replace(state, output_values=0),
        input_source=lambda clock: 0,
        input_delay=True,
        step_delays=True,
        stop_when=clock_cycles_reached(40),
    ):
        block.step()
        actual_state = block.state.state_machines[0]
        assert replace(actual_state, pin_values=0) == replace(
            expected_state, pin_values=0
        )


def test_state_machines_begin_at_their_start_address():
    block = PioBlock(
        [0xE021, 0xE022, 0xE023],  # set x, 1 / set x, 2 / set x, 3
        {1: StateMachineConfig(start=2), 3: StateMachineConfig(start=1)},
    )

    cycle = block.step()

    assert {n: s.x_register for n, s in cycle.after.state_machines.items()} == {
        1: 3,
        3: 2,
    }


def test_highest_numbered_state_machine_wins():
    opcodes = [0xE001, 0xE002]  # set pins, 1 / set pins, 2
    first = StateMachineConfig(set_count=2, start=0)
    second = StateMachineConfig(set_count=2, start=1)

    assert PioBlock(opcodes, [first, second]).step().after.output_values == 0b10
    assert PioBlock(opcodes, [second, first]).step().after.output_values == 0b01


def test_highest_numbered_state_machine_wins_with_unchanged_value():
    block = PioBlock(
        [0xE001, 0xE000],  # set pins, 1 / set pins, 0
        [
            StateMachineConfig(set_count=1, start=0),
            StateMachineConfig(set_count=1, start=1),
        ],
    )

    assert block.step().after.output_values == 0


def test_pin_directions_are_shared():
    block = PioBlock(
        [0xE083],  # set pindirs, 3
        [StateMachineConfig(set_base=4 * n, set_count=2) for n in range(4)],
    )

    after = block.step().after

    assert after.pin_directions == 0x3333
    assert all(s.pin_directions == 0x3333 for s in after.state_machines.values())


def test_setting_irq_flag_takes_precedence_over_clearing_it():
    opcodes = [0xC000, 0xC040]  # irq set 0 / irq clear 0

    for starts in ((0, 1), (1, 0)):
        block = PioBlock(opcodes, [StateMachineConfig(start=s) for s in starts])
        block.set_irq_flags(0b1)
        assert block.step().after.irq_flags == 0b1


def test_irq_flags_synchronize_state_machines():
    block = PioBlock(
        [0xC220, 0xE021, 0xA542, 0xC040],
        # irq wait 0 [2] / set x, 1 / nop [5] / irq clear 0
        [
            StateMachineConfig(start=0, wrap_target=1, wrap_top=1),
            StateMachineConfig(start=2, wrap_target=2),
        ],
    )

    activities = [c.state_machines[0].activity for c in run(block, 11)]

    # The flag is cleared during cycle 6. That is seen, and takes up, the one after.
    assert activities == (
        [Activity.EXECUTED]
        + [Activity.IRQ_WAIT] * 7
        + [Activity.DELAY] * 2
        + [Activity.EXECUTED]
    )


@pytest.mark.parametrize(
    "opcode, delay",
    [
        pytest.param(0xA020, 3, id="mov x, pins"),
        pytest.param(0x2020 | 0x80, 3, id="wait 1 pin 0"),
        pytest.param(0x2080, 2, id="wait 1 gpio 0"),
    ],
)
@pytest.mark.parametrize("bypass", [0, 1])
def test_delay_of_incoming_signals(opcode: int, delay: int, bypass: int):
    block = PioBlock(
        [opcode, 0xE021, 0x0002],  # ... / set x, 1 / jmp 2
        [StateMachineConfig(wrap_top=0 if opcode == 0xA020 else 2)],
        input_sync_bypass=bypass,
    )
    run(block, 5)
    block.set_inputs(0b1)

    for clock_cycles in range(10):
        after = block.step().after.state_machines[0]
        if after.x_register or after.program_counter:
            break

    assert clock_cycles == (delay - 2 if bypass else delay)


def test_outputs_are_seen_by_other_state_machine():
    block = PioBlock(
        [0xE001, 0x0001, 0xA020],  # set pins, 1 / jmp 1 / mov x, pins
        [StateMachineConfig(start=0), StateMachineConfig(start=2, wrap_target=2)],
        initial_state=BlockState(pin_directions=0b1),
    )

    x_register_series = [
        cycle.after.state_machines[1].x_register for cycle in run(block, 6)
    ]

    assert x_register_series == [0, 0, 0, 0, 1, 1]


def test_inputs_do_not_affect_outputs():
    block = PioBlock(
        [NOP],
        [StateMachineConfig()],
        initial_state=BlockState(pin_directions=0b01, output_values=0b10),
    )
    block.set_inputs(0b11)

    assert block.state.pin_values == 0b10
    assert block.state.state_machines[0].pin_values == 0b10


def test_put_and_get():
    block = PioBlock(
        [0x80A0, 0xA0C7, 0x8020],  # pull block / mov isr, osr / push block
        [StateMachineConfig(), StateMachineConfig()],
    )

    assert block.get(1) is None
    assert block.put(1, 0x1234)
    run(block, 3)
    assert block.get(0) is None
    assert block.get(1) == 0x1234
    assert block.get(1) is None


@pytest.mark.parametrize(
    "config, depth",
    [
        (StateMachineConfig(), 4),
        (StateMachineConfig(fifo_join_tx=True), 8),
        (StateMachineConfig(fifo_join_rx=True), 0),
    ],
)
def test_put_discards_when_full(config: StateMachineConfig, depth: int):
    block = PioBlock([NOP], [config])

    results = [block.put(0, value) for value in range(9)]

    assert results == [True] * depth + [False] * (9 - depth)
    assert list(block.state.state_machines[0].transmit_fifo) == list(range(depth))


def test_irq_flags_from_processor():
    block = PioBlock([NOP], [StateMachineConfig()])

    block.set_irq_flags(0b111)
    block.clear_irq_flags(0b010)

    assert block.state.irq_flags == 0b101
    assert block.state.state_machines[0].irq_flags == 0b101


def test_reported_activity():
    block = PioBlock(
        [0xE141, 0x80A0, 0xA081],  # set y, 1 [1] / pull block / mov exec, x
        [StateMachineConfig()],
        initial_state=BlockState(state_machines={0: State(x_register=0xE045)}),
    )

    cycles = run(block, 3)
    block.put(0, 1)
    cycles += run(block, 3)

    assert [
        (
            c.state_machines[0].activity,
            c.state_machines[0].opcode,
            c.state_machines[0].address,
        )
        for c in cycles
    ] == [
        (Activity.EXECUTED, 0xE141, 0),
        (Activity.DELAY, None, None),
        (Activity.STALLED, 0x80A0, 1),
        (Activity.EXECUTED, 0x80A0, 1),
        (Activity.EXECUTED, 0xA081, 2),
        (Activity.EXECUTED, 0xE045, None),
    ]
    assert cycles[0].before.clock == 0
    assert cycles[0].after is cycles[1].before


def test_continuing_from_earlier_state():
    block = PioBlock(
        [0x80A0, 0x6001, 0x4001, 0x0061],
        # pull block / out pins, 1 / in pins, 1 / jmp !y, 1
        [StateMachineConfig(), StateMachineConfig(out_base=1, in_base=1)],
        initial_state=BlockState(pin_directions=0b01),
    )
    run(block, 5)
    block.put(0, 0b1001)
    block.put(1, 0b0110)
    run(block, 4)
    saved = block.state

    expected = run(block, 20)
    block.set_inputs(0b10)
    run(block, 7)
    block.state = saved

    assert run(block, 20) == expected


def test_state_is_not_changed_by_later_steps():
    block = PioBlock([0x80A0], [StateMachineConfig()])  # pull block
    block.put(0, 1)
    saved = block.state

    run(block, 2)
    block.put(0, 2)

    assert list(saved.state_machines[0].transmit_fifo) == [1]


@pytest.mark.parametrize(
    "opcodes, message",
    [
        pytest.param([0xE021, 0xE0A0], "0xe0a0 at address 1", id="reserved SET"),
        pytest.param([0xE021, 0x0007], "address 7", id="outside of program"),
    ],
)
def test_errors(opcodes: List[int], message: str):
    block = PioBlock(opcodes, {2: StateMachineConfig(), 3: StateMachineConfig()})
    before = None

    with pytest.raises(EmulationError, match=f"State machine 2 .*{message}"):
        while True:
            before = block.state
            block.step()

    assert block.state is before


@pytest.mark.parametrize(
    "opcodes, state_machines, keywords",
    [
        pytest.param([], [StateMachineConfig()], {}, id="no opcodes"),
        pytest.param([NOP] * 33, [StateMachineConfig()], {}, id="too many opcodes"),
        pytest.param([NOP], [], {}, id="no state machines"),
        pytest.param([NOP], [StateMachineConfig()] * 5, {}, id="five state machines"),
        pytest.param([NOP], {4: StateMachineConfig()}, {}, id="number"),
        pytest.param(
            [NOP], [StateMachineConfig()], {"input_sync_bypass": -1}, id="bypass"
        ),
        pytest.param(
            [NOP],
            [StateMachineConfig()],
            {"initial_state": BlockState(state_machines={1: State()})},
            id="unknown state machine",
        ),
    ],
)
def test_validation(opcodes, state_machines, keywords):
    with pytest.raises(ValueError):
        PioBlock(opcodes, state_machines, **keywords)


def test_state_of_different_state_machines_is_rejected():
    block = PioBlock([NOP], [StateMachineConfig()])

    with pytest.raises(ValueError):
        block.state = BlockState(state_machines={1: State()})


def test_clock_dividers():
    block = PioBlock(
        [0xE022, 0x0041],  # set x, 2 / jmp x--, 1
        [StateMachineConfig(), StateMachineConfig(clock_divider=2.5)],
    )

    cycles = run(block, 10)

    assert [c.state_machines[1].activity is Activity.EXECUTED for c in cycles] == [
        clock in (0, 2, 4, 7, 9) for clock in range(10)
    ]
    assert cycles[1].state_machines[1].activity is Activity.NOT_CLOCKED
    assert block.state.clock == 10
    assert block.state.state_machines[0].clock == 10
    assert block.state.state_machines[1].clock == 5


def test_input_delay_does_not_depend_on_clock_divider():
    block = PioBlock(
        [0xA020],  # mov x, pins
        [StateMachineConfig(clock_divider=4)],
    )
    x_register_series = []

    for clock in range(20):
        block.set_inputs(clock)
        x_register_series.append(block.step().after.state_machines[0].x_register)

    assert x_register_series[::4] == [0, 1, 5, 9, 13]


@pytest.mark.parametrize(
    "cleared_at, continues_at",
    [
        pytest.param(2, 4, id="well before the next cycle"),
        pytest.param(3, 8, id="just before the next cycle"),
        pytest.param(4, 8, id="during the next cycle"),
    ],
)
def test_irq_wait_ends_on_any_system_clock_cycle(cleared_at: int, continues_at: int):
    block = PioBlock(
        [0xC020, 0xE021],  # irq wait 0 / set x, 1
        [StateMachineConfig(clock_divider=4)],
    )

    while not block.state.state_machines[0].x_register:
        if block.state.clock == cleared_at + 1:  # As if by a write during cleared_at
            block.clear_irq_flags(0b1)
        block.step()

    assert block.state.clock - 1 == continues_at


def test_side_set_of_stalled_instruction_is_only_repeated_when_clocked():
    block = PioBlock(
        [0x90A0, 0xE000],  # pull block side 1 / set pins, 0
        [
            StateMachineConfig(start=1, wrap_target=1, set_count=1),
            StateMachineConfig(side_set_count=1, clock_divider=3),
        ],
    )

    assert [c.after.output_values for c in run(block, 6)] == [1, 0, 0, 1, 0, 0]
