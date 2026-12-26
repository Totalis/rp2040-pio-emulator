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
    ShiftRegister,
    State,
    StateMachineConfig,
    StateMachineControl,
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


@pytest.mark.parametrize("bypass", [0, 1, 2])
@pytest.mark.parametrize(
    "opcode, sees_low",
    [
        pytest.param(0x2020, lambda cycle: _advanced(cycle), id="wait 0 pin 0"),
        pytest.param(0x2000, lambda cycle: _advanced(cycle), id="wait 0 gpio 0"),
        pytest.param(0x00C2, lambda cycle: _advanced(cycle), id="jmp pin, 2"),
        pytest.param(
            0xA020,
            lambda cycle: cycle.after.state_machines[0].x_register == 0,
            id="mov x, pins",
        ),
    ],
)
def test_visible_pins_are_those_that_the_instruction_sees(opcode, sees_low, bypass):
    seen = set()

    for changed_at in range(1, 8):  # The last one is after the instruction
        block = PioBlock(
            [NOP] * 6 + [opcode, NOP, NOP],
            [StateMachineConfig()],
            initial_state=BlockState(input_values=1),
            input_sync_bypass=bypass,
        )

        for clock in range(6):
            if clock == changed_at:
                block.set_inputs(0)
            block.step()

        if changed_at == 6:
            block.set_inputs(0)

        before = block.state
        visible = block.get_visible_pins(opcode)

        assert block.state is before
        assert sees_low(block.step()) == (visible & 1 == 0)
        seen.add(visible & 1)

    assert seen == {0, 1}


def _advanced(cycle: BlockCycle) -> bool:
    before, after = (s.state_machines[0] for s in (cycle.before, cycle.after))
    return after.program_counter == before.program_counter + 1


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


@pytest.mark.parametrize("out_sticky", [False, True])
def test_returning_to_state_with_other_pin_values(out_sticky: bool):
    block = PioBlock(
        [0xA000],  # mov pins, pins
        [StateMachineConfig(in_base=8, out_count=8, out_sticky=out_sticky)],
        initial_state=BlockState(pin_directions=0xFF),
        input_sync_bypass=0xFFFF,
    )
    block.set_inputs(0x1200)
    run(block, 5)
    saved = block.state

    for value in (0x12, 0x34, 0x56):
        block.state = replace(saved, pin_history=(value << 8,) * 3)
        block.step()
        assert block.state.output_values == value


def test_address_without_instruction():
    block = PioBlock(
        [0xE021, 0x0007],  # set x, 1 / jmp 7
        {2: StateMachineConfig(), 3: StateMachineConfig()},
    )
    before = None

    with pytest.raises(EmulationError, match="State machine 2 .*address 7"):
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


COUNT = [0xE000 | value for value in range(1, 17)]  # set pins, 1 .. set pins, 16


def outputs(block: PioBlock, clock_cycles: int) -> List[int]:
    return [cycle.after.output_values for cycle in run(block, clock_cycles)]


def activities(block: PioBlock, clock_cycles: int) -> List[Activity]:
    return [cycle.state_machines[0].activity for cycle in run(block, clock_cycles)]


def test_stop_and_start():
    block = PioBlock([0xE101, 0xE002], [StateMachineConfig()])  # set pins, 1 [1] / 2
    block.step()

    block.stop()
    assert activities(block, 3) == [Activity.STOPPED] * 3
    assert block.state.state_machines[0].delay_cycles == 1

    block.start()
    assert activities(block, 2) == [Activity.DELAY, Activity.EXECUTED]
    assert block.state.output_values == 2


def test_only_the_given_state_machines_are_stopped():
    block = PioBlock([NOP], [StateMachineConfig()] * 3)

    block.stop(0, 2)

    assert [c.activity for c in block.step().state_machines.values()] == [
        Activity.STOPPED,
        Activity.EXECUTED,
        Activity.STOPPED,
    ]


def test_clock_divider_runs_while_stopped():
    block = PioBlock(COUNT, [StateMachineConfig(clock_divider=4)])
    block.stop()
    run(block, 6)

    block.start()

    assert outputs(block, 7) == [0, 0, 1, 1, 1, 1, 2]


def test_irq_wait_ends_while_stopped():
    block = PioBlock(
        [0xC020, 0xE001], [StateMachineConfig()]
    )  # irq wait 0 / set pins, 1
    run(block, 2)

    block.stop()
    block.clear_irq_flags(0b1)
    block.step()
    block.set_irq_flags(0b1)
    block.start()

    assert outputs(block, 1) == [1]


def test_restart():
    state = State(
        program_counter=1,
        x_register=2,
        y_register=3,
        input_shift_register=ShiftRegister(4, 5),
        output_shift_register=ShiftRegister(6, 7),
        delay_cycles=8,
        exec_opcode=NOP,
        irq_wait_opcode=0xC020,
        transmit_fifo=deque([9]),
        receive_fifo=deque([10]),
    )
    block = PioBlock(
        COUNT,
        [StateMachineConfig()],
        initial_state=BlockState(state_machines={0: state}),
    )
    block.execute(0, 0x20C0)  # wait 1 irq 0

    block.restart()

    assert block.state.state_machines[0] == replace(
        state,
        input_shift_register=ShiftRegister(0, 0),
        output_shift_register=ShiftRegister(6, 32),
        delay_cycles=0,
        exec_opcode=None,
        irq_wait_opcode=None,
        output_values=0,
    )
    assert activities(block, 2) == [Activity.RESTARTING, Activity.EXECUTED]
    assert block.state.output_values == 2


@pytest.mark.parametrize(
    "clock_divider, expected_words", [(1, [3]), (2, [2, 3])], ids=["clocked", "skipped"]
)
def test_restart_loses_word_of_auto_pull(
    clock_divider: float, expected_words: List[int]
):
    block = PioBlock(
        [0x6028, NOP],  # out x, 8
        [
            StateMachineConfig(
                auto_pull=True, pull_threshold=4, clock_divider=clock_divider
            )
        ],
        initial_state=BlockState(
            state_machines={
                0: State(
                    output_shift_register=ShiftRegister(0x1234, 0),
                    transmit_fifo=deque([2, 3]),
                )
            }
        ),
    )
    block.step()  # Exceeds the threshold, so that the refill is due the next time

    block.restart()

    state = block.state.state_machines[0]
    assert state.output_shift_register == ShiftRegister(0x12, 32)
    assert state.transmit_fifo == deque(expected_words)


def test_restart_during_push():
    block = PioBlock(
        [0x8020, NOP],  # push block
        [StateMachineConfig()],
        initial_state=BlockState(
            state_machines={0: State(input_shift_register=ShiftRegister(7, 32))}
        ),
    )

    block.restart()
    run(block, 2)

    assert block.state.state_machines[0].receive_fifo == deque([7, 0])


def test_restart_during_other_instruction():
    block = PioBlock(COUNT, [StateMachineConfig()])

    block.restart()

    assert block.state.state_machines[0].program_counter == 0
    assert outputs(block, 3) == [0, 1, 2]


def test_restart_during_stalled_direct_instruction():
    block = PioBlock([NOP], [StateMachineConfig()])
    block.stop()
    block.execute(0, 0x80A0)  # pull block
    block.step()
    block.put(0, 1)

    block.restart()

    assert not block.state.state_machines[0].transmit_fifo


def test_restarting_does_not_start():
    block = PioBlock([NOP], [StateMachineConfig()])
    block.stop()

    block.restart()

    assert activities(block, 2) == [Activity.STOPPED] * 2


def test_set_clock_divider_takes_effect_after_current_period():
    block = PioBlock(COUNT, [StateMachineConfig(clock_divider=4)])
    block.step()

    block.set_clock_divider(0, 2)

    assert outputs(block, 8) == [1, 1, 1, 2, 2, 3, 3, 4]


def test_restart_clock_dividers():
    block = PioBlock(
        [NOP],
        [StateMachineConfig(clock_divider=3), StateMachineConfig(clock_divider=5)],
    )
    run(block, 4)

    block.restart_clock_dividers()

    assert [
        [c.state_machines[n].activity is Activity.EXECUTED for n in (0, 1)]
        for c in run(block, 7)
    ] == [
        [False, False],
        [True, True],
        [False, False],
        [False, False],
        [True, False],
        [False, False],
        [False, True],
    ]


def test_invalid_clock_divider_is_rejected():
    block = PioBlock([NOP], [StateMachineConfig()])

    with pytest.raises(ValueError):
        block.set_clock_divider(0, 0.5)


def test_execute_takes_the_place_of_an_instruction():
    block = PioBlock(COUNT, [StateMachineConfig()])
    run(block, 2)

    block.execute(0, 0xE71F)  # set pins, 31 [7]
    cycle = block.step()

    assert cycle.after.output_values == 31
    assert cycle.state_machines[0].opcode == 0xE71F
    assert cycle.state_machines[0].address is None
    assert outputs(block, 2) == [3, 4]


def test_execute_takes_the_place_of_a_delay_cycle():
    block = PioBlock([0xE201, 0xE002], [StateMachineConfig()])  # set pins, 1 [2] / 2
    block.step()

    block.execute(0, 0xE01F)  # set pins, 31

    assert outputs(block, 4) == [31, 31, 31, 2]


def test_execute_does_not_wait_for_clock_divider():
    block = PioBlock(COUNT, [StateMachineConfig(clock_divider=4)])
    block.step()

    block.execute(0, 0xE01F)  # set pins, 31

    assert outputs(block, 4) == [31, 31, 31, 2]


def test_execute_while_stopped():
    block = PioBlock(COUNT, [StateMachineConfig()])
    block.stop()

    block.execute(0, 0x0005)  # jmp 5

    assert activities(block, 2) == [Activity.EXECUTED, Activity.STOPPED]
    assert block.state.state_machines[0].program_counter == 5


def test_execute_stalls_until_complete():
    block = PioBlock(COUNT, [StateMachineConfig(clock_divider=4)])
    block.step()

    block.execute(0, 0x80A0)  # pull block
    assert activities(block, 5) == [Activity.STALLED] * 5
    block.put(0, 9)

    assert outputs(block, 4) == [1, 1, 2, 2]
    assert block.state.state_machines[0].output_shift_register == ShiftRegister(9, 0)


def test_execute_replaces_stalled_instruction():
    block = PioBlock(COUNT, [StateMachineConfig()])
    block.execute(0, 0x80A0)  # pull block
    block.step()

    block.execute(0, 0xE01F)  # set pins, 31

    assert outputs(block, 2) == [31, 1]


def test_restart_discards_stalled_instruction():
    block = PioBlock(COUNT, [StateMachineConfig()])
    block.execute(0, 0x80A0)  # pull block
    block.step()

    block.restart(0)

    assert outputs(block, 2) == [0, 1]


def test_execute_with_mov_exec():
    block = PioBlock(
        COUNT,
        [StateMachineConfig(clock_divider=4)],
        initial_state=BlockState(state_machines={0: State(x_register=0xE01F)}),
    )
    block.step()

    block.execute(0, 0xA081)  # mov exec, x

    assert outputs(block, 4) == [1, 31, 31, 2]


def test_execute_discards_instruction_supplied_by_program():
    block = PioBlock(
        [0xA081, 0xE001],  # mov exec, x / set pins, 1
        [StateMachineConfig()],
        initial_state=BlockState(state_machines={0: State(x_register=0xE002)}),
    )
    block.step()

    block.execute(0, NOP)

    assert outputs(block, 2) == [0, 1]


def test_execute_irq_wait_holds_up_delay_cycles():
    block = PioBlock([0xE201, 0xE002], [StateMachineConfig()])  # set pins, 1 [2] / 2
    block.step()

    block.execute(0, 0xC720)  # irq wait 0 [7]
    assert activities(block, 4) == [Activity.EXECUTED] + [Activity.IRQ_WAIT] * 3
    block.clear_irq_flags(0b1)

    assert activities(block, 4) == [
        Activity.IRQ_WAIT,
        Activity.DELAY,
        Activity.DELAY,
        Activity.EXECUTED,
    ]


def test_execute_irq_wait_replaces_flag_of_waiting_program():
    block = PioBlock([0xC220, 0xE001], [StateMachineConfig()])  # irq wait 0 [2] / 1
    run(block, 2)

    block.execute(0, 0xC021)  # irq wait 1
    run(block, 2)
    block.clear_irq_flags(0b10)

    assert outputs(block, 4) == [0, 0, 0, 1]


def test_irq_wait_does_not_end_during_direct_instruction():
    block = PioBlock(
        [0xC020, 0xE001], [StateMachineConfig()]
    )  # irq wait 0 / set pins, 1
    block.step()

    block.execute(0, 0x80A0)  # pull block
    block.step()
    block.clear_irq_flags(0b1)
    run(block, 2)
    block.set_irq_flags(0b1)
    block.put(0, 1)

    assert activities(block, 3) == [
        Activity.EXECUTED,
        Activity.IRQ_WAIT,
        Activity.IRQ_WAIT,
    ]


def test_execute_rejects_invalid_opcode():
    block = PioBlock([NOP], [StateMachineConfig()])

    with pytest.raises(ValueError):
        block.execute(0, 0x10000)


def test_clear_fifos():
    block = PioBlock([NOP], [StateMachineConfig()])
    block.put(0, 1)
    block.execute(0, 0x8020)  # push block
    block.step()

    block.clear_fifos(0)
    block.step()

    assert not block.state.state_machines[0].transmit_fifo
    assert not block.state.state_machines[0].receive_fifo


def test_clear_fifos_while_stalled_by_full_receive_fifo():
    block = PioBlock(
        [0x8020, 0xE001],  # push block / set pins, 1
        [StateMachineConfig(wrap_target=1)],
        initial_state=BlockState(
            state_machines={0: State(receive_fifo=deque([1, 2, 3, 4]))}
        ),
    )
    assert activities(block, 2) == [Activity.STALLED] * 2

    block.clear_fifos(0)

    assert activities(block, 1) == [Activity.EXECUTED]
    assert not block.state.state_machines[0].receive_fifo
    assert outputs(block, 1) == [1]


def test_fifo_access_after_clearing():
    block = PioBlock([NOP], [StateMachineConfig()])
    block.put(0, 1)
    block.execute(0, 0x8020)  # push block
    block.step()

    block.clear_fifos(0)

    assert block.get(0) is None
    assert block.put(0, 2)
    block.step()
    assert block.state.state_machines[0].transmit_fifo == deque([2])


def test_controls_are_part_of_the_state():
    block = PioBlock(COUNT, [StateMachineConfig(clock_divider=2.5)])
    run(block, 3)
    block.execute(0, 0x80A0)  # pull block
    block.step()
    state = block.state
    expected_states = [cycle.after for cycle in run(block, 10)]

    block.stop()
    block.set_clock_divider(0, 7)
    block.restart()
    block.state = state

    assert [cycle.after for cycle in run(block, 10)] == expected_states


def test_unknown_controls_are_rejected():
    with pytest.raises(ValueError):
        PioBlock(
            [NOP],
            [StateMachineConfig()],
            initial_state=BlockState(controls={1: StateMachineControl()}),
        )
