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
from typing import Callable, Dict, List, Optional, Tuple

from .bit_operations import pin_mask_32, update_bits_32
from .decoding.instruction_decoder import InstructionDecoder as NewInstructionDecoder
from .input_synchronizer import InputSynchronizer
from .instruction import (
    Emulation,
    InInstruction,
    Instruction,
    OutInstruction,
    ProgramCounterAdvance,
    PullInstruction,
)
from .instruction_decoder import InstructionDecoder
from .primitive_operations import write_pin_values
from .replacement import replace
from .shift_register import ShiftRegister
from .state import State
from .state_machine_config import StateMachineConfig
from .writes import NO_WRITES, PinWrite, Writes

# Instruction, how to emulate it, value for the side-set and number of delay cycles
_DecodedOpcode = Tuple[Optional[Instruction], Optional[Emulation], int | None, int]


class StateMachine:
    """
    Emulates a single state machine, one step at a time.

    Each step consists of a call to begin_step(), which obtains the values that are present at the
    start of the clock cycle, followed by one to complete_step(), which executes the instruction.

    Attributes
    ----------
    config : StateMachineConfig
        Settings of the state machine.
    state : State
        The current state.
    stalled : bool
        Indicates if the last instruction stalled and thus gets executed again.
    writes : Writes
        What was written to the GPIO pins and IRQ flags during the last step.
    """

    def __init__(
        self,
        opcodes: List[int],
        config: StateMachineConfig,
        *,
        number: int = 0,
        initial_state: State | None = None,
        input_source: Callable[[State], int] | None = None,
        irq_source: Callable[[State], int] | None = None,
        observe_pins: Callable[[State, bool], State] | None = None,
        input_delay: bool = False,
        input_sync_bypass: int = 0,
        slow_clock: bool = False,
        step_delays: bool = False,
    ):
        """
        Parameters
        ----------
        opcodes : List[int]
            Contents of the instruction memory.
        config : StateMachineConfig
            Settings of the state machine.
        number : int
            Number of the state machine, which is used by IRQ and WAIT IRQ instructions with REL.
        initial_state : State, optional
            Initial values to use. Defaults to an empty State at the start address of the config.
        observe_pins : Callable[[State, bool], State], optional
            Supplies the state with the pin values that are seen by instructions, instead of
            input_delay. Please refer to InstructionDecoder for more details.

        Please refer to emulate() for a description of the others.
        """

        self.state = (
            initial_state if initial_state else State(program_counter=config.start)
        )
        self.stalled = False
        self.writes = NO_WRITES

        if config.fifo_join_tx and self.state.receive_fifo:
            raise ValueError(
                "initial_state has a receive_fifo with contents, which requires 'fifo_join_tx' to be"
                " False"
            )

        if config.fifo_join_rx and self.state.transmit_fifo:
            raise ValueError(
                "initial_state has a transmit_fifo with contents, which requires 'fifo_join_rx' to be"
                " False"
            )

        self.config = config
        self._opcodes = opcodes
        self._input_source = input_source
        self._irq_source = irq_source
        self._slow_clock = slow_clock
        self._step_delays = step_delays
        self._wrap_top = (
            len(opcodes) - 1 if config.wrap_top is None else config.wrap_top
        )

        self._side_set_pins_mask = pin_mask_32(
            config.side_set_base, config.side_set_count
        )

        # Outcome of decoding each opcode that was executed so far
        self._decoded_opcodes: Dict[int, _DecodedOpcode] = {}

        # Clock cycle that the irq_source is to be invoked for next
        self._irq_flags_clock = self.state.clock

        # Delay cycles that make up the current step by themselves
        self._delay_only = 0

        # Outcome of applying the pin mapping to the write that is repeated because of out_sticky
        self._sticky_write: PinWrite | None = None
        self._sticky_writes = NO_WRITES

        self._input_synchronizer = (
            InputSynchronizer(self.state, input_source, input_sync_bypass)
            if input_delay
            else None
        )

        self._new_instruction_decoder = NewInstructionDecoder(
            config.side_set_count, config.side_set_opt
        )

        self._old_instruction_decoder = InstructionDecoder(
            (
                ShiftRegister.shift_right
                if config.shift_isr_right
                else ShiftRegister.shift_left
            ),
            (
                ShiftRegister.shift_right
                if config.shift_osr_right
                else ShiftRegister.shift_left
            ),
            config.in_base,
            config.out_base,
            config.out_count,
            config.set_base,
            config.set_count,
            config.jmp_pin,
            config.pull_threshold,
            config.push_threshold,
            observe_pins=(
                self._input_synchronizer.observe
                if self._input_synchronizer
                else observe_pins
            ),
            state_machine=number,
            status_sel=config.status_sel,
            status_n=config.status_n,
            receive_fifo_depth=config.receive_fifo_depth,
        )

    @property
    def next_opcode(self) -> int:
        """The opcode of the instruction that gets executed next."""

        return _next_opcode(self._opcodes, self.state)

    def delay_of(self, opcode: int) -> int:
        """Returns the number of delay cycles of an instruction."""

        _, delay_value = _extract_delay_and_side_set_from_opcode(
            opcode, self.config.side_set_count, self.config.side_set_opt
        )

        return delay_value

    def begin_step(self) -> bool:
        """
        Obtains the current pin values and IRQ flags.

        Returns True when this ends IRQ WAIT without taking up a clock cycle, so that the instruction
        that follows it gets executed during this step.
        """

        current_state = self.state

        if self._input_source:
            # Values written to a pin while it is an input appear once it becomes an output. Keep them
            # apart, so that they are not lost when the pin takes the value from the input_source.
            if current_state.output_values is None:
                current_state = replace(
                    current_state, output_values=current_state.pin_values
                )

            current_state = _drive_output_pins(
                replace(current_state, pin_values=self._input_source(current_state))
            )

        if self._irq_source:
            # Catch up with the delay cycles, if any, since the flags may have changed meanwhile
            for clock in range(self._irq_flags_clock, current_state.clock + 1):
                irq_flags = self._irq_source(replace(current_state, clock=clock)) & 0xFF
                current_state = replace(current_state, irq_flags=irq_flags)

            self._irq_flags_clock = current_state.clock + 1

        # The hardware leaves the waiting state of IRQ WAIT one system clock cycle after the flag has
        # been cleared. That takes up a whole cycle of the state machine, unless it has a slower clock.
        self.state = current_state

        if not self._slow_clock or not self.end_irq_wait():
            return False

        return self.state.delay_cycles == 0 and self._delay_only == 0

    def end_irq_wait(self) -> bool:
        """
        Leaves the waiting state of IRQ WAIT if its flag has been cleared. The hardware does this on any
        cycle of the system clock, including those that are skipped by the clock divider.

        Returns True when that was the case.
        """

        if not self._old_instruction_decoder.irq_wait_finished(self.state):
            return False

        delay_value = self.delay_of(self.next_opcode)

        self.state = replace(self.state, irq_wait_opcode=None)

        if self._step_delays:
            self.state = replace(
                self.state, delay_cycles=self.state.delay_cycles + delay_value
            )
        else:
            self._delay_only = delay_value

        return True

    def complete_step(self) -> bool:
        """
        Executes the current instruction, or a delay cycle.

        Returns False when the instruction is not supported, in which case nothing happens.
        """

        config = self.config
        current_state = self.state
        self.stalled = False
        self.writes = NO_WRITES

        if self._delay_only > 0:
            current_state = self._repeat_sticky_write(current_state)
            current_state = replace(
                current_state, clock=current_state.clock + self._delay_only
            )
            self._delay_only = 0
            self._finish_step(current_state)

            return True

        # IRQ WAIT holds up any remaining delay cycles. There are only some when it was supplied directly
        # during a delay, please refer to PioBlock.execute().
        if current_state.delay_cycles > 0 and current_state.irq_wait_opcode is None:
            # The OSR gets refilled during the delay cycles too
            if config.auto_pull:
                current_state = _refill_output_shift_register(
                    current_state, config.pull_threshold
                )

            current_state = self._repeat_sticky_write(current_state)
            self.writes = self._map_sticky_write(current_state)
            current_state = replace(
                current_state,
                clock=current_state.clock + 1,
                delay_cycles=current_state.delay_cycles - 1,
            )
            self._finish_step(current_state)

            return True

        opcode = _next_opcode(self._opcodes, current_state)
        waiting_for_irq = current_state.irq_wait_opcode is not None

        # Take the instruction supplied by OUT EXEC or MOV EXEC, if any. Please refer to the Forced
        # and EXEC'd Instructions section (3.5.7) within the RP2040 Datasheet for more details.
        exec_opcode = current_state.exec_opcode
        if exec_opcode is not None:
            current_state = replace(current_state, exec_opcode=None)

        instruction, emulation, side_set_value, delay_value = self._decode(opcode)

        if emulation is None:
            return False

        state_before = current_state
        condition_met = emulation.condition(current_state)
        if condition_met:
            # Stall the state machine if it attempts to fill an empty OSR and execute 'OUT' within
            # the same clock cycle. Please refer to the Autopull Details section (3.4.5.2) within
            # the RP2040 Datasheet for more details.
            if (
                isinstance(instruction, OutInstruction)
                and config.auto_pull
                and current_state.output_shift_register.counter >= config.pull_threshold
            ):
                new_state = None

            # Do nothing if it attempts to execute 'PULL' when the OSR is already full. Please refer
            # to the Autopull Details section (3.5.4.2) in the RP2040 Datasheet for more details.
            elif (
                isinstance(instruction, PullInstruction)
                and config.auto_pull
                and current_state.output_shift_register.counter == 0
            ):
                new_state = current_state
            else:
                new_state = emulation.emulate(current_state)

            # Stall the state machine if it attempts to automatically push the contents of the ISR
            # into a full FIFO. The shift is discarded because the same instruction gets executed
            # again on the next clock cycle. Please refer to the Autopush Details section (3.5.4.1)
            # within the RP2040 Datasheet for more details.
            if (
                new_state is not None
                and isinstance(instruction, InInstruction)
                and config.auto_push
                and new_state.input_shift_register.counter >= config.push_threshold
                and len(new_state.receive_fifo) >= config.receive_fifo_depth
            ):
                new_state = None

            if new_state is not None:
                current_state = new_state
            else:
                self.stalled = True

        # An 'OUT' only refills the OSR within the same clock cycle upon reaching the threshold
        # exactly. The refill takes place on the next clock cycle when it shifts out more than that.
        # This was measured on the RP2040 and differs from the pseudocode in its datasheet.
        refill_postponed = (
            isinstance(instruction, OutInstruction)
            and not self.stalled
            and (delay_value == 0 or self._step_delays)
            and current_state.output_shift_register.counter > config.pull_threshold
        )

        current_state = _apply_side_effects(
            instruction,
            opcode,
            current_state,
            config.auto_push,
            config.push_threshold,
            config.auto_pull and not refill_postponed,
            config.pull_threshold,
            config.receive_fifo_depth,
        )

        executed = condition_met and not self.stalled and not waiting_for_irq
        pin_values_mask = pin_directions_mask = 0

        if executed and emulation.pin_data is not None:
            data = (
                emulation.pin_data(state_before)
                if config.out_sticky or config.inline_out_en
                else 0
            )

            # The enable bit does not apply to SET. This was measured on the RP2040.
            enabled = (
                not config.inline_out_en
                or emulation.uses_set_pins
                or bool(data >> config.out_en_sel & 1)
            )

            if enabled:
                pin_values_mask = emulation.pin_values_mask
                pin_directions_mask = emulation.pin_directions_mask
            else:
                current_state = replace(
                    current_state,
                    pin_values=state_before.pin_values,
                    pin_directions=state_before.pin_directions,
                    output_values=state_before.output_values,
                )

            # There is only one of these for both the pin values and the pin directions. A write that is
            # not enabled, or has no pins, replaces it too. This was measured on the RP2040.
            if config.out_sticky:
                sticky_write = PinWrite(
                    data=data,
                    uses_set_pins=emulation.uses_set_pins,
                    to_directions=emulation.writes_pin_directions,
                )
                current_state = replace(
                    current_state, sticky_write=sticky_write if enabled else None
                )

        elif current_state.sticky_write:
            current_state = self._repeat_sticky_write(current_state)
            sticky_writes = self._map_sticky_write(current_state)
            pin_values_mask = sticky_writes.pin_values_mask
            pin_directions_mask = sticky_writes.pin_directions_mask

        # A stalled instruction repeats its side-set on each clock cycle, but IRQ WAIT does not while it
        # is waiting. This only matters when the pins are also written by another state machine, and
        # was measured on the RP2040.
        if (
            config.side_set_count > 0
            and side_set_value is not None
            and not waiting_for_irq
        ):
            if config.side_set_pindirs:
                pin_directions_mask |= self._side_set_pins_mask
                current_state = _apply_side_set_to_pin_directions(
                    current_state,
                    config.side_set_base,
                    config.side_set_count,
                    side_set_value,
                )
            else:
                pin_values_mask |= self._side_set_pins_mask
                current_state = _apply_side_set_to_pin_values(
                    current_state,
                    config.side_set_base,
                    config.side_set_count,
                    side_set_value,
                )

        current_state = _drive_output_pins(current_state)

        # The side-set has already taken precedence over the instruction within the new state
        self.writes = _determine_writes(
            emulation if executed else None,
            pin_values_mask,
            pin_directions_mask,
            current_state,
        )

        clock = current_state.clock + 1
        changes: Dict[str, int] = {}

        if self.stalled:
            # Keep the supplied instruction, if any, until it completes
            if exec_opcode is not None:
                changes["exec_opcode"] = exec_opcode
        else:
            # The program counter does not advance for supplied instructions. IRQ WAIT advances it
            # before it starts to wait.
            if exec_opcode is None and not waiting_for_irq:
                changes["program_counter"] = _advance_program_counter(
                    emulation,
                    condition_met,
                    config.wrap_target,
                    self._wrap_top,
                    current_state.program_counter,
                )

            # This includes the delay cycles of OUT EXEC and MOV EXEC, which take place before the
            # supplied instruction gets executed. The RP2040 Datasheet states that they are ignored
            # but this was found not to be the case when measured on the hardware.
            # Those of IRQ WAIT take place once it has finished waiting.
            if current_state.irq_wait_opcode is None and delay_value > 0:
                if self._step_delays:
                    changes["delay_cycles"] = current_state.delay_cycles + delay_value
                else:
                    current_state = self._repeat_sticky_write(current_state)
                    clock += delay_value

        self._finish_step(replace(current_state, clock=clock, **changes))

        return True

    def skip_step(self) -> None:
        """
        Makes the state machine idle for a cycle of the system clock, because it is stopped for example.
        Any write that is repeated because of out_sticky still takes place.
        """

        self.end_irq_wait()
        self.stalled = False
        self.writes = NO_WRITES

        if self.state.sticky_write:
            self.state = self._repeat_sticky_write(self.state)
            self.writes = self._map_sticky_write(self.state)

    def _decode(self, opcode: int) -> _DecodedOpcode:
        decoded_opcode = self._decoded_opcodes.get(opcode)

        if decoded_opcode is None:
            side_set_value, delay_value = _extract_delay_and_side_set_from_opcode(
                opcode, self.config.side_set_count, self.config.side_set_opt
            )

            instruction = self._new_instruction_decoder.decode(opcode)

            emulation = (
                self._old_instruction_decoder.create_emulation(instruction)
                if instruction
                else self._old_instruction_decoder.decode(opcode)
            )

            decoded_opcode = (instruction, emulation, side_set_value, delay_value)

            # MOV PINS, PINS remembers the pin values that it has read, so it is only used once
            if opcode & 0xE0E7 != 0xA000:
                self._decoded_opcodes[opcode] = decoded_opcode

        return decoded_opcode

    def _map_sticky_write(self, state: State) -> Writes:
        """
        Applies the pin mapping to the write that is repeated because of out_sticky, if any. The hardware
        does so on each clock cycle, so that the write moves along with changes to the pin mapping.
        """

        pin_write = state.sticky_write

        if pin_write is None:
            return NO_WRITES

        if pin_write is not self._sticky_write:
            config = self.config
            base, count = (
                (config.set_base, config.set_count)
                if pin_write.uses_set_pins
                else (config.out_base, config.out_count)
            )
            mask = pin_mask_32(base, count)
            values = update_bits_32(0, pin_write.data, base, count)

            self._sticky_write = pin_write
            self._sticky_writes = (
                Writes(pin_directions_mask=mask, pin_directions=values)
                if pin_write.to_directions
                else Writes(pin_values_mask=mask, pin_values=values)
            )

        return self._sticky_writes

    def _repeat_sticky_write(self, state: State) -> State:
        """Writes to the pins once more, which only matters when something else has written to them."""

        if state.sticky_write is None:
            return state

        if not self.config.out_sticky:  # It was turned off in the meantime
            return replace(state, sticky_write=None)

        writes = self._map_sticky_write(state)
        values = (_written_values(state) & ~writes.pin_values_mask) | writes.pin_values
        directions = (
            state.pin_directions & ~writes.pin_directions_mask
        ) | writes.pin_directions

        if state.output_values is None:
            return replace(state, pin_values=values, pin_directions=directions)

        return _drive_output_pins(
            replace(state, output_values=values, pin_directions=directions)
        )

    def _finish_step(self, new_state: State) -> None:
        if self._input_synchronizer:
            self._input_synchronizer.record(self.state.clock + 1, new_state)

        self.state = new_state


def _next_opcode(opcodes: List[int], state: State) -> int:
    if state.irq_wait_opcode is not None:
        return state.irq_wait_opcode

    if state.exec_opcode is not None:
        return state.exec_opcode

    return opcodes[state.program_counter]


def _advance_program_counter(
    emulation: Emulation,
    condition_met: bool,
    wrap_bottom: int,
    wrap_top: int,
    program_counter: int,
) -> int:
    advance = emulation.program_counter_advance

    if (
        advance is ProgramCounterAdvance.NEVER
        or (advance is ProgramCounterAdvance.WHEN_CONDITION_MET and not condition_met)
        or (advance is ProgramCounterAdvance.WHEN_CONDITION_NOT_MET and condition_met)
    ):
        return program_counter

    if program_counter == wrap_top:
        return wrap_bottom

    # There are 32 addresses, with the last one being followed by the first
    return (program_counter + 1) & 0x1F


def _apply_side_effects(
    instruction: Optional[Instruction],
    opcode: int,
    state: State,
    auto_push: bool,
    push_threshold: int,
    auto_pull: bool,
    pull_threshold: int,
    receive_fifo_depth: int,
) -> State:
    if (
        isinstance(instruction, InInstruction)
        and auto_push
        and state.input_shift_register.counter >= push_threshold
        and len(state.receive_fifo) < receive_fifo_depth
    ):
        new_receive_fifo = state.receive_fifo.copy()
        new_receive_fifo.append(state.input_shift_register.contents)
        new_input_shift_register = ShiftRegister(0, 0)

        state = replace(
            state,
            receive_fifo=new_receive_fifo,
            input_shift_register=new_input_shift_register,
        )
    elif (opcode & 0xE0E0) == 0x0040:
        state = replace(state, x_register=(state.x_register - 1) & 0xFFFF_FFFF)
    elif (opcode & 0xE0E0) == 0x0080:
        state = replace(state, y_register=(state.y_register - 1) & 0xFFFF_FFFF)

    # Refill the OSR irrespective of which instruction was executed. Please refer to the Autopull
    # Details section (3.5.4.2) within the RP2040 Datasheet for more details.
    if auto_pull:
        state = _refill_output_shift_register(state, pull_threshold)

    return state


def _refill_output_shift_register(state: State, pull_threshold: int) -> State:
    if state.output_shift_register.counter < pull_threshold or not state.transmit_fifo:
        return state

    new_transmit_fifo = state.transmit_fifo.copy()
    new_output_shift_register = ShiftRegister(new_transmit_fifo.popleft(), 0)

    return replace(
        state,
        transmit_fifo=new_transmit_fifo,
        output_shift_register=new_output_shift_register,
    )


def _extract_delay_and_side_set_from_opcode(
    opcode: int, side_set_count: int, side_set_opt: bool
) -> Tuple[int | None, int]:
    combined_values = (opcode >> 8) & 0x1F
    bits_for_delay = 5 - side_set_count - int(side_set_opt)
    delay_value = combined_values & ((1 << bits_for_delay) - 1)
    side_set_value = combined_values >> bits_for_delay

    if side_set_opt:
        # The most significant bit enables the side-set. Please refer to the Side-set section
        # (3.5.1) within the RP2040 Datasheet for more details.
        enabled = side_set_value >> side_set_count
        side_set_value &= (1 << side_set_count) - 1

        if not enabled:
            return (None, delay_value)

    return (side_set_value, delay_value)


def _apply_side_set_to_pin_directions(
    state: State, pin_base: int, pin_count: int, pin_directions: int
) -> State:
    new_pin_directions = update_bits_32(
        state.pin_directions, pin_directions, pin_base, pin_count
    )
    return replace(state, pin_directions=new_pin_directions)


def _apply_side_set_to_pin_values(
    state: State, pin_base: int, pin_count: int, pin_values: int
) -> State:
    return write_pin_values(state, pin_values, pin_base, pin_count)


def _written_values(state: State) -> int:
    return state.pin_values if state.output_values is None else state.output_values


def _determine_writes(
    executed: Emulation | None,
    pin_values_mask: int,
    pin_directions_mask: int,
    new_state: State,
) -> Writes:
    irq_flags_set = executed.irq_flags_set if executed else 0
    irq_flags_cleared = executed.irq_flags_cleared if executed else 0

    if not (
        pin_values_mask or pin_directions_mask or irq_flags_set or irq_flags_cleared
    ):
        return NO_WRITES

    return Writes(
        pin_values_mask=pin_values_mask,
        pin_values=_written_values(new_state) & pin_values_mask,
        pin_directions_mask=pin_directions_mask,
        pin_directions=new_state.pin_directions & pin_directions_mask,
        irq_flags_set=irq_flags_set,
        irq_flags_cleared=irq_flags_cleared,
    )


def _drive_output_pins(state: State) -> State:
    """Updates the pins that are outputs with the values written to them."""

    if state.output_values is None:
        return state

    masked_outputs = state.output_values & state.pin_directions
    masked_inputs = state.pin_values & ~state.pin_directions

    pin_values = masked_outputs | masked_inputs

    return (
        state
        if pin_values == state.pin_values
        else replace(state, pin_values=pin_values)
    )
