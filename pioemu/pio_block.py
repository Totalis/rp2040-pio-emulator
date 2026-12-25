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
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .state import State
from .state_machine import StateMachine
from .state_machine_config import StateMachineConfig
from .writes import NO_WRITES, Writes


class EmulationError(Exception):
    """Raised when a state machine is unable to continue. The state remains as it was."""


@dataclass(frozen=True, kw_only=True)
class BlockState:
    """
    State of a PIO block at the start of a clock cycle.

    Attributes
    ----------
    clock : int
        Number of system clock cycles that have elapsed.
    input_values : int
        Values that are applied to the GPIO pins from the outside.
    output_values : int
        Values written to the GPIO pins, including those that are inputs.
    pin_directions : int
        Directions of the GPIO pins: 1 for outputs and 0 for inputs.
    irq_flags : int
        The eight IRQ flags.
    state_machines : Mapping[int, State]
        State of each state machine by its number. The GPIO pins and IRQ flags within these are always
        the same as those of the block.
    pin_history : Tuple[int, ...]
        Values that were present on the GPIO pins during the last three clock cycles, oldest first.
        State machines see the pins this late. When empty, the pins are taken to have had their
        current values beforehand.
    """

    clock: int = 0
    input_values: int = 0
    output_values: int = 0
    pin_directions: int = 0
    irq_flags: int = 0
    state_machines: Mapping[int, State] = field(default_factory=dict)
    pin_history: Tuple[int, ...] = ()

    @property
    def pin_values(self) -> int:
        """Values that are present on the GPIO pins."""

        return (self.output_values & self.pin_directions) | (
            self.input_values & ~self.pin_directions
        )


class Activity(Enum):
    """What a state machine did during a clock cycle."""

    EXECUTED = auto()
    STALLED = auto()  # The instruction did not complete and will be executed again
    IRQ_WAIT = auto()  # Waiting for the flag of an IRQ WAIT instruction to be cleared
    DELAY = auto()
    NOT_CLOCKED = auto()  # Skipped by the clock divider


@dataclass(frozen=True, kw_only=True)
class StateMachineCycle:
    """
    What a state machine did during a clock cycle.

    Attributes
    ----------
    activity : Activity
        Kind of activity.
    opcode : int, optional
        Opcode of the instruction, or None when there is none, such as for a delay cycle.
    address : int, optional
        Address of the instruction. This is also None while waiting because of IRQ WAIT and when the
        instruction was supplied by OUT EXEC or MOV EXEC.
    writes : Writes
        What was written to the GPIO pins and IRQ flags.
    """

    activity: Activity
    opcode: int | None
    address: int | None
    writes: Writes


_NOT_CLOCKED = StateMachineCycle(
    activity=Activity.NOT_CLOCKED, opcode=None, address=None, writes=NO_WRITES
)


@dataclass(frozen=True, kw_only=True)
class BlockCycle:
    """
    Outcome of a single clock cycle.

    Attributes
    ----------
    before : BlockState
        State at the start of the clock cycle.
    after : BlockState
        State at the end of the clock cycle.
    state_machines : Mapping[int, StateMachineCycle]
        What each state machine did, by its number.
    """

    before: BlockState
    after: BlockState
    state_machines: Mapping[int, StateMachineCycle]


class PioBlock:
    """
    Emulates a PIO block with up to four state machines, which share its instruction memory, GPIO pins
    and IRQ flags.

    Each step is a single cycle of the system clock. State machines with a clock divider only run during
    some of them, with the dividers having been restarted together at clock cycle zero.

    Changes to the GPIO pins are seen as late as they are on the hardware: three cycles of the system
    clock for incoming signals and four for outputs, or one fewer for JMP PIN and WAIT GPIO.
    """

    def __init__(
        self,
        opcodes: Sequence[int],
        state_machines: Sequence[StateMachineConfig] | Mapping[int, StateMachineConfig],
        *,
        initial_state: BlockState | None = None,
        input_sync_bypass: int = 0,
    ):
        """
        Parameters
        ----------
        opcodes : Sequence[int]
            Contents of the instruction memory, starting from address 0.
        state_machines : Sequence[StateMachineConfig] or Mapping[int, StateMachineConfig]
            Settings of the state machines, either starting from number 0 or by their number.
        initial_state : BlockState, optional
            Initial values to use. State machines that are left out begin with an empty State at the
            start address within their settings.
        input_sync_bypass : int, optional
            Bit mask of the GPIO pins with bypassed input synchronizers, whose changes are seen two
            clock cycles sooner.
        """

        if not 1 <= len(opcodes) <= 32:
            raise ValueError("PioBlock() requires between 1 and 32 opcodes")

        configs = (
            dict(state_machines)
            if isinstance(state_machines, Mapping)
            else dict(enumerate(state_machines))
        )

        if not configs or not all(number in range(4) for number in configs):
            raise ValueError(
                "PioBlock() requires between one and four state machines, numbered from 0 to 3"
            )

        if not 0 <= input_sync_bypass <= 0xFFFF_FFFF:
            raise ValueError(
                "PioBlock() invalid value for keyword argument: 'input_sync_bypass'"
            )

        if initial_state is None:
            initial_state = BlockState()

        self._opcodes: List[int] = list(opcodes)
        self._configs: Dict[int, StateMachineConfig] = dict(sorted(configs.items()))
        self._input_sync_bypass = input_sync_bypass

        # Pin values that are currently seen through the input mapping and by JMP PIN and WAIT GPIO
        self._mapped_pins = 0
        self._direct_pins = 0

        states = {
            number: State(program_counter=config.start)
            for number, config in self._configs.items()
        }
        states.update(initial_state.state_machines)

        if states.keys() != self._configs.keys():
            raise ValueError("PioBlock() initial_state has an unknown state machine")

        self._state_machines = {
            number: StateMachine(
                self._opcodes,
                config,
                number=number,
                initial_state=states[number],
                observe_pins=self._observe_pins,
                step_delays=True,
            )
            for number, config in self._configs.items()
        }

        self._state = _synchronize(replace(initial_state, state_machines=states))

    @property
    def state(self) -> BlockState:
        """
        The current state, which never changes once obtained. Assign it to continue from there.
        """

        return self._state

    @state.setter
    def state(self, state: BlockState) -> None:
        if state.state_machines.keys() != self._configs.keys():
            raise ValueError("The state is for different state machines")

        self._state = _synchronize(state)

    def set_inputs(self, input_values: int) -> None:
        """Applies the given values to the GPIO pins from the outside. Outputs are unaffected."""

        self._change(input_values=input_values & 0xFFFF_FFFF)

    def set_irq_flags(self, flags: int) -> None:
        """Sets the IRQ flags within the given bit mask, as the processor would."""

        self._change(irq_flags=self._state.irq_flags | (flags & 0xFF))

    def clear_irq_flags(self, flags: int) -> None:
        """Clears the IRQ flags within the given bit mask, as the processor would."""

        self._change(irq_flags=self._state.irq_flags & ~flags)

    def put(self, number: int, value: int) -> bool:
        """
        Writes to the transmit FIFO of the given state machine, as the processor would.

        Returns False when it is full, in which case the value is discarded as it is by the hardware.
        """

        state = self._state.state_machines[number]

        if len(state.transmit_fifo) >= self._configs[number].transmit_fifo_depth:
            return False

        transmit_fifo = state.transmit_fifo.copy()
        transmit_fifo.append(value & 0xFFFF_FFFF)
        self._change_state_machine(number, transmit_fifo=transmit_fifo)

        return True

    def get(self, number: int) -> int | None:
        """
        Reads from the receive FIFO of the given state machine, as the processor would.

        Returns None when it is empty.
        """

        state = self._state.state_machines[number]

        if not state.receive_fifo:
            return None

        receive_fifo = state.receive_fifo.copy()
        value = receive_fifo.popleft()
        self._change_state_machine(number, receive_fifo=receive_fifo)

        return value

    def step(self) -> BlockCycle:
        """
        Emulates a single clock cycle.

        Raises EmulationError when a state machine is at an address without an instruction, or when
        its instruction is not supported.
        """

        before = self._state
        pin_values = before.pin_values
        oldest, older, previous = before.pin_history
        bypass = self._input_sync_bypass

        # Please refer to InputSynchronizer for an explanation of these delays
        self._mapped_pins = (oldest & ~bypass) | (previous & bypass)
        self._direct_pins = (older & ~bypass) | (pin_values & bypass)

        cycles = {
            number: self._step_state_machine(
                number, before.state_machines[number], config.is_clocked(before.clock)
            )
            for number, config in self._configs.items()
        }

        output_values = before.output_values
        pin_directions = before.pin_directions
        irq_flags_set = irq_flags_cleared = 0

        # The write from the highest-numbered state machine is applied to each pin. Setting an IRQ flag
        # takes precedence over clearing it. Please refer to the Pin Mapping (3.2.5) and IRQ Flags
        # (3.2.6) sections within the RP2040 Datasheet for more details.
        for cycle in cycles.values():
            writes = cycle.writes
            output_values = (
                output_values & ~writes.pin_values_mask
            ) | writes.pin_values
            pin_directions = (
                pin_directions & ~writes.pin_directions_mask
            ) | writes.pin_directions
            irq_flags_set |= writes.irq_flags_set
            irq_flags_cleared |= writes.irq_flags_cleared

        self._state = _synchronize(
            BlockState(
                clock=before.clock + 1,
                input_values=before.input_values,
                output_values=output_values,
                pin_directions=pin_directions,
                irq_flags=(before.irq_flags & ~irq_flags_cleared) | irq_flags_set,
                state_machines={
                    number: machine.state
                    for number, machine in self._state_machines.items()
                },
                pin_history=(older, previous, pin_values),
            )
        )

        return BlockCycle(before=before, after=self._state, state_machines=cycles)

    def _step_state_machine(
        self, number: int, state: State, clocked: bool
    ) -> StateMachineCycle:
        machine = self._state_machines[number]
        machine.state = state

        if not clocked:
            machine.end_irq_wait()
            return _NOT_CLOCKED

        if (
            state.program_counter >= len(self._opcodes)
            and state.delay_cycles == 0
            and state.exec_opcode is None
            and state.irq_wait_opcode is None
        ):
            raise EmulationError(
                f"State machine {number} has no instruction at address {state.program_counter}"
            )

        machine.begin_step()

        opcode: int | None = None
        address: int | None = None

        if state.delay_cycles > 0:
            activity = Activity.DELAY
        elif state.irq_wait_opcode is not None:
            activity = Activity.IRQ_WAIT
            opcode = state.irq_wait_opcode
        else:
            activity = Activity.EXECUTED
            opcode = machine.next_opcode
            address = state.program_counter if state.exec_opcode is None else None

        if not machine.complete_step():
            location = (
                "supplied by EXEC" if address is None else f"at address {address}"
            )
            raise EmulationError(
                f"State machine {number} does not support instruction 0x{opcode:04x} {location}"
            )

        if activity is Activity.EXECUTED and machine.stalled:
            activity = Activity.STALLED

        return StateMachineCycle(
            activity=activity, opcode=opcode, address=address, writes=machine.writes
        )

    def _observe_pins(self, state: State, mapped: bool) -> State:
        return replace(
            state, pin_values=self._mapped_pins if mapped else self._direct_pins
        )

    def _change(self, **changes: Any) -> None:
        self._state = _synchronize(replace(self._state, **changes))

    def _change_state_machine(self, number: int, **changes: Any) -> None:
        states = dict(self._state.state_machines)
        states[number] = replace(states[number], **changes)
        self._state = replace(self._state, state_machines=states)


def _synchronize(state: BlockState) -> BlockState:
    """Provides the state machines with the GPIO pins and IRQ flags of the block."""

    pin_values = state.pin_values

    return replace(
        state,
        state_machines={
            number: (
                machine_state
                if machine_state.pin_values == pin_values
                and machine_state.output_values == state.output_values
                and machine_state.pin_directions == state.pin_directions
                and machine_state.irq_flags == state.irq_flags
                else replace(
                    machine_state,
                    pin_values=pin_values,
                    output_values=state.output_values,
                    pin_directions=state.pin_directions,
                    irq_flags=state.irq_flags,
                )
            )
            for number, machine_state in state.state_machines.items()
        },
        pin_history=state.pin_history or (pin_values,) * 3,
    )
