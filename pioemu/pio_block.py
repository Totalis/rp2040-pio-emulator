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
import dataclasses
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .replacement import replace
from .shift_register import ShiftRegister
from .state import State
from .state_machine import StateMachine
from .state_machine_config import StateMachineConfig
from .state_machine_control import StateMachineControl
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
    controls : Mapping[int, StateMachineControl]
        What the processor controls for each state machine, by its number.
    configs : Mapping[int, StateMachineConfig]
        Settings of each state machine, by its number.
    opcodes : Tuple[int | None, ...]
        Contents of the instruction memory, starting from address 0. None for those without any.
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
    controls: Mapping[int, StateMachineControl] = field(default_factory=dict)
    configs: Mapping[int, StateMachineConfig] = field(default_factory=dict)
    opcodes: Tuple[int | None, ...] = ()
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
    STOPPED = auto()
    RESTARTING = auto()  # Idle because of a restart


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
        instruction was supplied by OUT EXEC, MOV EXEC or execute().
    writes : Writes
        What was written to the GPIO pins and IRQ flags.
    """

    activity: Activity
    opcode: int | None
    address: int | None
    writes: Writes


_IDLE_CYCLES = {
    activity: StateMachineCycle(
        activity=activity, opcode=None, address=None, writes=NO_WRITES
    )
    for activity in (Activity.NOT_CLOCKED, Activity.STOPPED, Activity.RESTARTING)
}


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
    some of them. The dividers start together, and keep running while a state machine is stopped.

    All state machines are running to begin with. Methods that control them, such as stop(), take effect
    from the next step. Several of them may be called in between two steps.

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
            start address within their settings, or with the clock divider of these. The opcodes and
            settings above are used instead of those that this contains.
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

        # The program may get larger, so the wrap address has to be independent of its size
        configs = {
            number: (
                dataclasses.replace(config, wrap_top=len(opcodes) - 1)
                if config.wrap_top is None
                else config
            )
            for number, config in sorted(configs.items())
        }

        self._input_sync_bypass = input_sync_bypass

        # Pin values that are currently seen through the input mapping and by JMP PIN and WAIT GPIO
        self._mapped_pins = 0
        self._direct_pins = 0

        # Controls at the end of the current step
        self._next_controls: Dict[int, StateMachineControl] = {}

        states = {
            number: State(program_counter=config.start)
            for number, config in configs.items()
        }
        states.update(initial_state.state_machines)

        if states.keys() != configs.keys():
            raise ValueError("PioBlock() initial_state has an unknown state machine")

        controls = {
            number: StateMachineControl(clock_divider=config.clock_divider)
            for number, config in configs.items()
        }
        controls.update(initial_state.controls)

        if controls.keys() != configs.keys():
            raise ValueError("PioBlock() initial_state has unknown controls")

        # Contents of the instruction memory, which the state machines have a reference to
        self._opcodes: List[int] = list(opcodes)

        self._state_machines = {
            number: self._create_state_machine(number, config, states[number])
            for number, config in configs.items()
        }

        self._state = _synchronize(
            replace(
                initial_state,
                state_machines=states,
                controls=controls,
                configs=configs,
                opcodes=tuple(opcodes),
            )
        )

    @property
    def state(self) -> BlockState:
        """
        The current state, which never changes once obtained. Assign it to continue from there.
        """

        return self._state

    @state.setter
    def state(self, state: BlockState) -> None:
        if not (
            state.state_machines.keys()
            == state.controls.keys()
            == state.configs.keys()
            == self._state_machines.keys()
        ):
            raise ValueError("The state is for different state machines")

        self._state = _synchronize(state)
        self._apply_settings()

    def set_opcodes(self, address: int, *opcodes: int) -> None:
        """
        Replaces the contents of the instruction memory from the given address onwards.

        State machines execute these from the next step, also when they have stalled at one of the
        addresses. An instruction that was completed keeps its delay cycles. The processor writes a
        single opcode at a time, so use a call and a step for each of them when that matters.
        """

        if not opcodes or address < 0 or address + len(opcodes) > 32:
            raise ValueError("set_opcodes() requires addresses between 0 and 31")

        if not all(0 <= opcode <= 0xFFFF for opcode in opcodes):
            raise ValueError("set_opcodes() requires 16-bit opcodes")

        memory = list(self._state.opcodes)
        memory += [None] * (address + len(opcodes) - len(memory))
        memory[address : address + len(opcodes)] = opcodes

        self._state = replace(self._state, opcodes=tuple(memory))
        self._apply_settings()

    def configure(self, number: int, **settings: Any) -> None:
        """
        Changes settings of the given state machine from the next step, even when it is running. The
        others remain as they are. Please refer to StateMachineConfig for their names.

        Joining the FIFOs, or separating them, discards the contents of both like clear_fifos(). A write
        to the pins that is repeated because of out_sticky moves along with the pin mapping, and ends
        when out_sticky is turned off.

        Use set_clock_divider() for the clock divider. There is no start address to change, but
        execute() can be used for jumping to another one.
        """

        for name in ("start", "clock_divider"):
            if name in settings:
                raise ValueError(f"configure() is unable to change '{name}'")

        previous = self._state.configs[number]

        try:
            config = dataclasses.replace(previous, **settings)
        except (TypeError, ValueError) as error:
            raise ValueError(f"configure() {error}") from None

        if config.wrap_top is None:
            config = dataclasses.replace(config, wrap_top=len(self._state.opcodes) - 1)

        # The number of side-set pins determines which bits of an instruction are its delay. That of
        # IRQ WAIT has been determined when it was executed, even though it takes place afterwards.
        state = self._state.state_machines[number]
        if state.irq_wait_opcode is not None:
            self._change_state_machine(
                number,
                delay_cycles=state.delay_cycles
                + self._state_machines[number].delay_of(state.irq_wait_opcode),
                irq_wait_opcode=_without_delay_and_side_set(state.irq_wait_opcode),
            )

        self._state = replace(
            self._state, configs={**self._state.configs, number: config}
        )
        self._apply_settings()

        if (config.fifo_join_tx, config.fifo_join_rx) != (
            previous.fifo_join_tx,
            previous.fifo_join_rx,
        ):
            self.clear_fifos(number)

    def set_inputs(self, input_values: int) -> None:
        """Applies the given values to the GPIO pins from the outside. Outputs are unaffected."""

        self._change(input_values=input_values & 0xFFFF_FFFF)

    def get_visible_pins(self, opcode: int) -> int:
        """
        Returns the values of the GPIO pins that the given instruction would see during the next step.

        These are how the pins were a few cycles ago, depending on the instruction. Bit 0 is always
        GPIO 0, because in_base has yet to be applied.
        """

        self._sample_pins()

        is_wait_gpio = opcode & 0xE060 == 0x2000
        is_jmp_pin = opcode & 0xE0E0 == 0x00C0

        return self._direct_pins if is_wait_gpio or is_jmp_pin else self._mapped_pins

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

        self._finish_clearing_fifos(number)
        state = self._state.state_machines[number]

        if len(state.transmit_fifo) >= self._state.configs[number].transmit_fifo_depth:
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

        self._finish_clearing_fifos(number)
        state = self._state.state_machines[number]

        if not state.receive_fifo:
            return None

        receive_fifo = state.receive_fifo.copy()
        value = receive_fifo.popleft()
        self._change_state_machine(number, receive_fifo=receive_fifo)

        return value

    def clear_fifos(self, number: int) -> None:
        """
        Discards the contents of both FIFOs of the given state machine during the next step.

        The hardware clears the FIFOs by joining them for a moment. This makes room in a full receive
        FIFO at once, so an instruction that has stalled because of that completes during the same step.
        The word that it pushes is lost too. This was measured on the RP2040.
        """

        self._change_control(number, clearing_fifos=True)

    def start(self, *numbers: int) -> None:
        """Makes the given state machines run their program, or all of them when there are none given."""

        for number in numbers or self._state_machines:
            self._change_control(number, enabled=True)

    def stop(self, *numbers: int) -> None:
        """
        Stops the given state machines, or all of them when there are none given.

        They remain as they are until started again, including during a delay. Instructions supplied to
        execute() still run.
        """

        for number in numbers or self._state_machines:
            self._change_control(number, enabled=False)

    def restart(self, *numbers: int) -> None:
        """
        Restarts the given state machines, or all of them when there are none given.

        This clears the input shift register, both shift counters, the remaining delay cycles, waiting
        because of IRQ WAIT, any instruction supplied by OUT EXEC, MOV EXEC or execute() and the write
        that is repeated because of out_sticky. The program counter, scratch registers and contents of
        the output shift register remain, and so does whether the state machine is running, in which
        case it is idle for one cycle.

        The instruction that would have been executed during that cycle still accesses the FIFOs, and
        so do auto-pull and auto-push. It has no other effect and gets executed again afterwards, so a
        word taken from the transmit FIFO is lost. This was measured on the RP2040.
        """

        for number in numbers or self._state_machines:
            state = self._state.state_machines[number]
            result = self._preview_step(number)

            self._change_state_machine(
                number,
                transmit_fifo=result.transmit_fifo,
                receive_fifo=result.receive_fifo,
                input_shift_register=ShiftRegister(0, 0),
                output_shift_register=ShiftRegister(
                    state.output_shift_register.contents, 32
                ),
                delay_cycles=0,
                exec_opcode=None,
                irq_wait_opcode=None,
                sticky_write=None,
            )
            self._change_control(number, direct_opcode=None, restarting=True)

    def set_clock_divider(self, number: int, clock_divider: float) -> None:
        """
        Changes the clock divider of the given state machine, from the end of its current period.

        Follow this by restart_clock_dividers() for it to take effect without waiting for that.
        """

        self._change_control(number, clock_divider=clock_divider)

    def restart_clock_dividers(self, *numbers: int) -> None:
        """
        Restarts the clock dividers of the given state machines, or of all of them when there are none
        given. They skip the next step and begin a new period with the one after it, and so run in sync
        with each other.
        """

        controls = dict(self._state.controls)
        for number in numbers or self._state_machines:
            controls[number] = controls[number].restart_clock_divider(self._state.clock)

        self._state = replace(self._state, controls=controls)

    def execute(self, number: int, opcode: int) -> None:
        """
        Makes the given state machine execute an instruction during the next step, even when it is
        stopped or skipped by its clock divider.

        The instruction takes the place of what the state machine would have done, which it continues
        with afterwards. Its delay cycles are ignored. When it stalls, it is executed again during each
        step until it completes, gets replaced by another call or the state machine is restarted.
        """

        if not 0 <= opcode <= 0xFFFF:
            raise ValueError("execute() requires a 16-bit opcode")

        # An instruction from OUT EXEC or MOV EXEC that is yet to be executed gets lost
        self._change_state_machine(number, exec_opcode=None)
        self._change_control(number, direct_opcode=opcode)

    def step(self) -> BlockCycle:
        """
        Emulates a single clock cycle.

        Raises EmulationError when a state machine is at an address without an instruction, or when
        its instruction is not supported.
        """

        before = self._state
        pin_values = before.pin_values
        _, older, previous = before.pin_history

        self._next_controls = {}
        self._sample_pins()

        cycles = {
            number: self._step_state_machine(
                number, before.state_machines[number], before.controls[number]
            )
            for number in self._state_machines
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
            replace(
                before,
                clock=before.clock + 1,
                output_values=output_values,
                pin_directions=pin_directions,
                irq_flags=(before.irq_flags & ~irq_flags_cleared) | irq_flags_set,
                state_machines={
                    number: (
                        _without_fifo_contents(machine.state)
                        if before.controls[number].clearing_fifos
                        else machine.state
                    )
                    for number, machine in self._state_machines.items()
                },
                controls=self._next_controls,
                pin_history=(older, previous, pin_values),
            )
        )

        return BlockCycle(before=before, after=self._state, state_machines=cycles)

    def _sample_pins(self) -> None:
        """Obtains the pin values that are seen by instructions during the current clock cycle."""

        oldest, older, previous = self._state.pin_history
        bypass = self._input_sync_bypass

        # Please refer to InputSynchronizer for an explanation of these delays
        self._mapped_pins = (oldest & ~bypass) | (previous & bypass)
        self._direct_pins = (older & ~bypass) | (self._state.pin_values & bypass)

    def _preview_step(self, number: int) -> State:
        """Returns what the state of a state machine would be after the next step."""

        state = self._state.state_machines[number]
        control = self._state.controls[number]
        machine = self._state_machines[number]

        if control.direct_opcode is not None:
            machine.state = replace(
                state,
                exec_opcode=control.direct_opcode,
                delay_cycles=0,
                irq_wait_opcode=None,
            )
        elif (
            control.enabled
            and control.is_clocked(self._state.clock)
            and not control.restarting
            and not self._is_without_instruction(state)
        ):
            machine.state = state
        else:
            return state

        self._sample_pins()
        machine.complete_step()

        return machine.state

    def _is_without_instruction(self, state: State) -> bool:
        return (
            (
                state.program_counter >= len(self._opcodes)
                or self._state.opcodes[state.program_counter] is None
            )
            and state.delay_cycles == 0
            and state.exec_opcode is None
            and state.irq_wait_opcode is None
        )

    def _step_state_machine(
        self, number: int, state: State, control: StateMachineControl
    ) -> StateMachineCycle:
        config = self._state.configs[number]

        if (
            control.clearing_fifos
            and not config.fifo_join_rx
            and len(state.receive_fifo) >= config.receive_fifo_depth > 0
        ):
            # Make room for another word. The others are discarded at the end of the step anyway.
            state = replace(state, receive_fifo=deque(list(state.receive_fifo)[1:]))

        machine = self._state_machines[number]
        machine.state = state

        self._next_controls[number] = control.advance_clock(self._state.clock)

        if control.restarting or control.clearing_fifos:
            self._next_controls[number] = replace(
                self._next_controls[number], restarting=False, clearing_fifos=False
            )

        if control.direct_opcode is not None:
            return self._execute_directly(number, control.direct_opcode)

        if not control.enabled:
            idle = Activity.STOPPED
        elif not control.is_clocked(self._state.clock):
            idle = Activity.NOT_CLOCKED
        elif control.restarting:
            idle = Activity.RESTARTING
        else:
            idle = None

        if idle:
            machine.skip_step()

            if machine.writes is not NO_WRITES:
                return replace(_IDLE_CYCLES[idle], writes=machine.writes)

            return _IDLE_CYCLES[idle]

        if self._is_without_instruction(state):
            raise EmulationError(
                f"State machine {number} has no instruction at address {state.program_counter}"
            )

        machine.begin_step()

        opcode: int | None = None
        address: int | None = None

        if state.irq_wait_opcode is not None:
            activity = Activity.IRQ_WAIT
            opcode = state.irq_wait_opcode
        elif state.delay_cycles > 0:
            activity = Activity.DELAY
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

    def _execute_directly(self, number: int, opcode: int) -> StateMachineCycle:
        machine = self._state_machines[number]
        state = machine.state

        # An earlier IRQ WAIT does not end meanwhile, not even when its flag has been cleared
        machine.state = replace(
            state, exec_opcode=opcode, delay_cycles=0, irq_wait_opcode=None
        )
        machine.complete_step()

        # Either the instruction itself when it stalled, or the one supplied by OUT EXEC or MOV EXEC.
        # The latter is executed during the next cycle of the system clock too.
        self._next_controls[number] = replace(
            self._next_controls[number], direct_opcode=machine.state.exec_opcode
        )

        # Continue afterwards with what the state machine was doing. The delay cycles of the
        # instruction are ignored.
        delay_cycles = state.delay_cycles
        irq_wait_opcode = state.irq_wait_opcode

        if machine.state.irq_wait_opcode is not None:
            # There is a single waiting state, so this ends waiting for the flag of an earlier IRQ WAIT.
            # Only the delay cycles of that one remain.
            if irq_wait_opcode is not None:
                delay_cycles += machine.delay_of(irq_wait_opcode)

            irq_wait_opcode = _without_delay_and_side_set(opcode)

        machine.state = replace(
            machine.state,
            exec_opcode=None,
            delay_cycles=delay_cycles,
            irq_wait_opcode=irq_wait_opcode,
        )

        return StateMachineCycle(
            activity=Activity.STALLED if machine.stalled else Activity.EXECUTED,
            opcode=opcode,
            address=None,
            writes=machine.writes,
        )

    def _create_state_machine(
        self, number: int, config: StateMachineConfig, initial_state: State
    ) -> StateMachine:
        return StateMachine(
            self._opcodes,
            config,
            number=number,
            initial_state=initial_state,
            observe_pins=self._observe_pins,
            step_delays=True,
        )

    def _apply_settings(self) -> None:
        """Provides the state machines with the instruction memory and settings of the current state."""

        self._opcodes[:] = [opcode or 0 for opcode in self._state.opcodes]

        for number, config in self._state.configs.items():
            if self._state_machines[number].config is not config:
                # Its state gets supplied at the beginning of each step
                self._state_machines[number] = self._create_state_machine(
                    number, config, State()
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

    def _finish_clearing_fifos(self, number: int) -> None:
        """Clears the FIFOs now, since the processor accesses them after having done so."""

        if self._state.controls[number].clearing_fifos:
            self._change_control(number, clearing_fifos=False)
            self._change_state_machine(
                number, transmit_fifo=deque(), receive_fifo=deque()
            )

    def _change_control(self, number: int, **changes: Any) -> None:
        controls = dict(self._state.controls)
        controls[number] = dataclasses.replace(controls[number], **changes)
        self._state = replace(self._state, controls=controls)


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


def _without_delay_and_side_set(opcode: int) -> int:
    return opcode & 0xE0FF


def _without_fifo_contents(state: State) -> State:
    return replace(state, transmit_fifo=deque(), receive_fifo=deque())
