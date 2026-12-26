# Copyright 2021, 2022, 2023, 2025 Nathan Young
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
from functools import partial
from typing import Callable, List, Optional, Tuple, TypeVar

from .bit_operations import pin_mask_32, reverse_bits_32
from .conditions import (
    always,
    gpio_low,
    gpio_high,
    input_shift_register_full,
    negate,
    output_shift_register_empty,
    x_register_equals_zero,
    x_register_not_equal_to_y_register,
    x_register_not_equal_to_zero,
    y_register_equals_zero,
    y_register_not_equal_to_zero,
)
from .instruction import (
    Emulation,
    InInstruction,
    Instruction,
    IrqInstruction,
    JmpInstruction,
    OutInstruction,
    ProgramCounterAdvance,
    PullInstruction,
    PushInstruction,
    WaitInstruction,
)
from .instructions.irq import (
    irq_clear,
    irq_set,
    irq_set_and_wait,
    wait_for_irq,
)
from .instructions.pull import (
    pull_blocking,
    pull_nonblocking,
)
from .instructions.push import (
    push_blocking,
    push_nonblocking,
)
from .primitive_operations import (
    read_from_isr,
    shift_into_isr,
    read_from_osr,
    shift_from_osr,
    read_from_pins,
    read_from_receive_fifo_status,
    read_from_transmit_fifo_status,
    read_from_x,
    read_from_y,
    stall_unless_predicate_met,
    supplies_value,
    write_to_exec,
    write_to_isr,
    write_to_osr,
    write_to_pin_directions,
    write_to_pins,
    write_to_program_counter,
    write_to_x,
    write_to_y,
    write_to_null,
)
from .shift_register import ShiftRegister
from .state import State

T = TypeVar("T")


class InstructionDecoder:
    """
    Decodes opcodes representing instructions into callables that emulate those
    instructions.
    """

    def __init__(
        self,
        shift_isr_method: Callable[[ShiftRegister, int], Tuple[ShiftRegister, int]],
        shift_osr_method: Callable[[ShiftRegister, int], Tuple[ShiftRegister, int]],
        in_base: int,
        out_base: int,
        out_count: int,
        set_base: int,
        set_count: int,
        jmp_pin: int,
        pull_threshold: int,
        push_threshold: int,
        observe_pins: Callable[[State, bool], State] | None = None,
        state_machine: int = 0,
        status_sel: int = 0,
        status_n: int = 0,
        receive_fifo_depth: int = 4,
    ):
        """
        Parameters
        ----------
        isr_shift_method : Callable[[ShiftRegister, int], Tuple[ShiftRegister, int]]
            Method to use to shift the contents of the Input Shift Register.
        osr_shift_method : Callable[[ShiftRegister, int], Tuple[ShiftRegister, int]]
            Method to use to shift the contents of the Output Shift Register.
        in_base : int
            First pin to use for IN, MOV (from PINS) and WAIT PIN instructions.
        out_base : int
            First pin to use for OUT instructions.
        out_count : int
            Number of consecutive pins to write for OUT instructions.
        set_base : int
            First pin to use for SET instructions.
        set_count : int
            Number of consecutive pins to write for SET instructions.
        jmp_pin : int
            Pin that determines the branch taken by JMP PIN instructions.
        pull_threshold : int
            Number of bits shifted out of the Output Shift Register before it is considered empty.
        push_threshold : int
            Number of bits shifted into the Input Shift Register before it is considered full.
        observe_pins : Callable[[State, bool], State], optional
            Supplies the state with the pin values that are seen by instructions when these differ
            from the ones currently present on the pins. The second argument is True for those that
            use the input mapping.
        state_machine : int
            Number of the state machine, which is added to the relative indices of IRQ flags.
        status_sel : int
            FIFO to use for MOV (from STATUS) instructions: 0 for transmit and 1 for receive.
        status_n : int
            Number of words that the above FIFO is compared with.
        receive_fifo_depth : int
            Number of words that fit in the receive FIFO.
        """

        self.shift_isr_method = shift_isr_method
        self.shift_osr_method = shift_osr_method
        self.in_base = in_base
        self.out_base = out_base
        self.out_count = out_count
        self.set_base = set_base
        self.set_count = set_count
        self.observe_pins = observe_pins

        self.osr_empty_condition = partial(output_shift_register_empty, pull_threshold)
        self.isr_full_condition = partial(input_shift_register_full, push_threshold)
        self.state_machine = state_machine
        self.receive_fifo_depth = receive_fifo_depth

        self.decoding_functions: List[Callable[[int], Optional[Emulation]]] = [
            lambda _: None,
            lambda _: None,
            lambda _: None,
            lambda _: None,
            lambda _: None,
            self._decode_mov,
            lambda _: None,
            self._decode_set,
        ]

        self.jmp_conditions: List[Callable[[State], bool]] = [
            always,
            x_register_equals_zero,
            x_register_not_equal_to_zero,
            y_register_equals_zero,
            y_register_not_equal_to_zero,
            x_register_not_equal_to_y_register,
            self._using_observed_pins(partial(gpio_high, jmp_pin), mapped=False),
            negate(self.osr_empty_condition),
        ]

        read_from_status = partial(
            (
                read_from_receive_fifo_status
                if status_sel
                else read_from_transmit_fifo_status
            ),
            status_n,
        )

        # The reserved sources and destinations below behave as measured on the RP2040: sources
        # supply the same value as STATUS and data written to destinations is discarded.
        self.in_sources: List[Callable[[State], int]] = [
            self._using_observed_pins(partial(read_from_pins, in_base)),
            read_from_x,
            read_from_y,
            supplies_value(0),
            read_from_status,
            read_from_status,
            read_from_isr,
            read_from_osr,
        ]

        self.mov_sources: List[Callable[[State], int]] = [
            self._using_observed_pins(partial(read_from_pins, in_base)),
            read_from_x,
            read_from_y,
            supplies_value(0),
            read_from_status,
            read_from_status,
            read_from_isr,
            read_from_osr,
        ]

        self.out_pins_mask = pin_mask_32(out_base, out_count)
        self.set_pins_mask = pin_mask_32(set_base, set_count)

        self.mov_destinations: List[
            Callable[[Callable[[State], int], State], State] | None
        ] = [
            partial(write_to_pins, self.out_base, self.out_count),
            write_to_x,
            write_to_y,
            write_to_null,
            write_to_exec,
            write_to_program_counter,
            write_to_isr,
            write_to_osr,
        ]

        # FIXME: Different signature used by write_to_isr() conflicts with type-hints
        self.out_destinations = [
            partial(write_to_pins, self.out_base, self.out_count),
            write_to_x,
            write_to_y,
            write_to_null,
            partial(write_to_pin_directions, self.out_base, self.out_count),
            write_to_program_counter,
            write_to_isr,
            write_to_exec,
        ]

        self.set_destinations: List[
            Callable[[Callable[[State], int], State], State] | None
        ] = [
            partial(write_to_pins, self.set_base, self.set_count),
            write_to_x,
            write_to_y,
            write_to_null,
            partial(write_to_pin_directions, self.set_base, self.set_count),
            write_to_null,
            write_to_null,
            write_to_null,
        ]

    def create_emulation(
        self, instruction: Optional[Instruction]
    ) -> Optional[Emulation]:
        """
        Returns an emulation for the given instruction.

        Parameters:
        instruction (Instruction): The instruction to be emulated.

        Returns:
        Emulation: Emulation for the given instruction or None when invalid/not supported
        """

        match instruction:
            case InInstruction():
                emulation = self._decode_in(instruction)
            case IrqInstruction():
                emulation = self._decode_irq(instruction)
            case JmpInstruction():
                emulation = self._decode_jmp(instruction)
            case OutInstruction():
                emulation = self._decode_out(instruction)
            case PullInstruction():
                emulation = self._decode_pull(instruction)
            case PushInstruction():
                emulation = self._decode_push(instruction)
            case WaitInstruction():
                emulation = self._decode_wait(instruction)
            case _:
                emulation = None

        return emulation

    def decode(self, opcode: int) -> Optional[Emulation]:
        """
        Decodes the given opcode and returns a callable which emulates it.

        Parameters:
        opcode (int): The opcode to decode.

        Returns:
        Emulation: Emulation for the given opcode or None when invalid/not supported
        """

        decoding_function = self.decoding_functions[(opcode >> 13) & 7]
        return decoding_function(opcode)

    def _decode_irq(self, instruction: IrqInstruction) -> Emulation:
        flag = self._irq_flag(instruction.index, instruction.relative)

        emulate: Callable[[State], State | None]

        if instruction.clear:
            emulate = partial(irq_clear, flag)
        elif instruction.wait:
            emulate = partial(irq_set_and_wait, flag, instruction.opcode)
        else:
            emulate = partial(irq_set, flag)

        return Emulation(
            always,
            emulate,
            ProgramCounterAdvance.ALWAYS,
            instruction,
            irq_flags_set=0 if instruction.clear else 1 << flag,
            irq_flags_cleared=1 << flag if instruction.clear else 0,
        )

    def irq_wait_finished(self, state: State) -> bool:
        """
        Determines if the state machine is waiting because of IRQ WAIT although its flag is no longer
        set.
        """

        if state.irq_wait_opcode is None:
            return False

        flag = self._irq_flag(
            state.irq_wait_opcode & 7, bool(state.irq_wait_opcode & 0x10)
        )

        return not state.irq_flags & (1 << flag)

    def _irq_flag(self, index: int, relative: bool) -> int:
        """Returns the number of the IRQ flag that is selected by an instruction."""

        if relative:  # Only affects the two least significant bits
            return (index & 4) | ((index + self.state_machine) & 3)

        return index

    def _decode_jmp(self, instruction: JmpInstruction) -> Optional[Emulation]:
        condition = self.jmp_conditions[instruction.condition]

        if condition is None:
            return None

        return Emulation(
            condition,
            partial(
                write_to_program_counter, supplies_value(instruction.target_address)
            ),
            ProgramCounterAdvance.WHEN_CONDITION_NOT_MET,
            instruction,
        )

    def _decode_mov(self, opcode: int) -> Optional[Emulation]:
        read_from_source = self.mov_sources[opcode & 7]

        destination = (opcode >> 5) & 7
        write_to_destination = self.mov_destinations[destination]

        if read_from_source is None or write_to_destination is None:
            return None

        operation = (opcode >> 3) & 3

        if operation == 1:
            data_supplier = lambda state: read_from_source(state) ^ 0xFFFF_FFFF
        elif operation == 2:
            data_supplier = lambda state: reverse_bits_32(read_from_source(state))
        elif operation == 3:
            # Reserved according to the datasheet. This was measured on the RP2040.
            data_supplier = lambda state: reverse_bits_32(
                read_from_source(state) ^ 0xFFFF_FFFF
            )
        else:
            data_supplier = read_from_source

        if destination == 0:
            # The data is needed twice, but reading the pins may invoke the input_source
            data_supplier = _evaluated_once(data_supplier)

        if destination == 5:  # Program counter
            program_counter_advance = ProgramCounterAdvance.NEVER
        else:
            program_counter_advance = ProgramCounterAdvance.ALWAYS

        return Emulation(
            always,
            partial(write_to_destination, data_supplier),
            program_counter_advance,
            pin_values_mask=self.out_pins_mask if destination == 0 else 0,
            pin_data=data_supplier if destination == 0 else None,
        )

    def _decode_in(self, instruction: InInstruction) -> Emulation:
        read_from_source = self.in_sources[instruction.source]

        return Emulation(
            always,
            partial(
                shift_into_isr,
                read_from_source,
                self.shift_isr_method,
                instruction.bit_count,
            ),
            ProgramCounterAdvance.ALWAYS,
            instruction,
        )

    def _decode_out(self, instruction: OutInstruction) -> Optional[Emulation]:
        write_to_destination = self.out_destinations[instruction.destination]

        if write_to_destination is None:
            return None

        def emulate_out(state: State) -> State:
            state, shift_result = shift_from_osr(
                self.shift_osr_method, instruction.bit_count, state
            )

            # Somewhat hacky workaround because 'OUT, ISR' also sets ISR shift counter to the
            # bit_count but no other command where the ISR is written to has a similar effect.
            # See the description of the ISR destination on section 3.4.5.2 of the RP2040 Datasheet
            if write_to_destination == write_to_isr:
                return write_to_destination(
                    supplies_value(shift_result), state, count=instruction.bit_count
                )

            return write_to_destination(supplies_value(shift_result), state)

        if instruction.destination == 5:  # Program counter
            program_counter_advance = ProgramCounterAdvance.NEVER
        else:
            program_counter_advance = ProgramCounterAdvance.ALWAYS

        return Emulation(
            always,
            emulate_out,
            program_counter_advance,
            instruction,
            pin_values_mask=self.out_pins_mask if instruction.destination == 0 else 0,
            pin_directions_mask=(
                self.out_pins_mask if instruction.destination == 4 else 0
            ),
            pin_data=(
                (
                    lambda state: shift_from_osr(
                        self.shift_osr_method, instruction.bit_count, state
                    )[1]
                )
                if instruction.destination in (0, 4)
                else None
            ),
            writes_pin_directions=instruction.destination == 4,
        )

    def _decode_set(self, opcode: int) -> Optional[Emulation]:
        destination = (opcode >> 5) & 7
        write_to_destination = self.set_destinations[destination]

        if write_to_destination is None:
            return None

        return Emulation(
            always,
            partial(write_to_destination, supplies_value(opcode & 0x1F)),
            ProgramCounterAdvance.ALWAYS,
            pin_values_mask=self.set_pins_mask if destination == 0 else 0,
            pin_directions_mask=self.set_pins_mask if destination == 4 else 0,
            pin_data=supplies_value(opcode & 0x1F) if destination in (0, 4) else None,
            uses_set_pins=True,
            writes_pin_directions=destination == 4,
        )

    def _decode_pull(self, instruction: PullInstruction) -> Emulation:
        condition = self.osr_empty_condition if instruction.if_empty else always

        return Emulation(
            condition,
            pull_blocking if instruction.block else pull_nonblocking,
            ProgramCounterAdvance.ALWAYS,
            instruction,
        )

    def _decode_push(self, instruction: PushInstruction) -> Emulation:
        condition = self.isr_full_condition if instruction.if_full else always

        return Emulation(
            condition,
            partial(
                push_blocking if instruction.block else push_nonblocking,
                fifo_depth=self.receive_fifo_depth,
            ),
            ProgramCounterAdvance.ALWAYS,
            instruction,
        )

    def _decode_wait(self, instruction: WaitInstruction) -> Emulation:
        if instruction.source == 2:  # IRQ
            flag = self._irq_flag(instruction.index & 7, bool(instruction.index & 0x10))

            return Emulation(
                always,
                partial(wait_for_irq, flag, instruction.polarity),
                ProgramCounterAdvance.ALWAYS,
                irq_flags_cleared=1 << flag if instruction.polarity else 0,
            )

        if instruction.source == 1:  # Pin, relative to the input pin mapping
            pin_number = (instruction.index + self.in_base) % 32
        else:
            pin_number = instruction.index

        if instruction.source == 3:
            # Reserved according to the datasheet. The RP2040 does not wait at all.
            condition = always
        elif instruction.polarity:
            condition = partial(gpio_high, pin_number)
        else:
            condition = partial(gpio_low, pin_number)

        observed_condition = self._using_observed_pins(
            condition, mapped=instruction.source == 1
        )

        return Emulation(
            always,
            partial(stall_unless_predicate_met, observed_condition),
            ProgramCounterAdvance.ALWAYS,
        )

    def _using_observed_pins(
        self, function: Callable[[State], T], mapped: bool = True
    ) -> Callable[[State], T]:
        """Makes a function which reads the pins use the values seen by the state machine."""

        observe_pins = self.observe_pins

        if observe_pins is None:
            return function

        return lambda state: function(observe_pins(state, mapped))


def _evaluated_once(data_supplier: Callable[[State], int]) -> Callable[[State], int]:
    """Makes a function that remembers its outcome for the state that it was last invoked with."""

    last_state: State | None = None
    data = 0

    def supply_data(state: State) -> int:
        nonlocal last_state, data

        if state is not last_state:
            data = data_supplier(state)
            last_state = state

        return data

    return supply_data
