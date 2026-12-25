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
import inspect
import logging
from dataclasses import replace
from typing import Callable, Generator, List, Optional, Tuple

from .bit_operations import update_bits_32
from .decoding.instruction_decoder import InstructionDecoder as NewInstructionDecoder
from .instruction import (
    Emulation,
    InInstruction,
    Instruction,
    OutInstruction,
    ProgramCounterAdvance,
    PullInstruction,
)
from .input_synchronizer import InputSynchronizer
from .instruction_decoder import InstructionDecoder
from .primitive_operations import write_pin_values
from .shift_register import ShiftRegister
from .state import State


def emulate(
    opcodes: List[int],
    *,
    stop_when: Callable[[int, State], bool],
    initial_state: State | None = None,
    input_source: Callable[[State], int] | Callable[[int], int] | None = None,
    irq_source: Callable[[State], int] | None = None,
    auto_pull: bool = False,
    auto_push: bool = False,
    pull_threshold: int = 32,
    push_threshold: int = 32,
    fifo_join_tx: bool = False,
    fifo_join_rx: bool = False,
    shift_isr_right: bool = True,
    shift_osr_right: bool = True,
    in_base: int = 0,
    out_base: int = 0,
    out_count: int = 32,
    set_base: int = 0,
    set_count: int = 5,
    side_set_base: int = 0,
    side_set_count: int = 0,
    side_set_opt: bool = False,
    side_set_pindirs: bool = False,
    jmp_pin: int = 0,
    input_delay: bool = False,
    input_sync_bypass: int = 0,
    state_machine: int = 0,
    status_sel: int = 0,
    status_n: int = 0,
    slow_clock: bool = False,
    step_delays: bool = False,
    wrap_target: int = 0,
    wrap_top: int | None = None,
) -> Generator[Tuple[State, State], None, None]:
    """
    Create and return a generator for emulating the given PIO program.

    Parameters
    ----------
    opcodes : List[int]
        PIO program to emulate.
    stop_when : function
        Predicate used to determine if the emulation should stop or continue.
    initial_state : State, optional
        Initial values to use.
    input_source : Callable, optional
        Invoked before each instruction to obtain the values currently present on the GPIO pins. This
        includes each delay cycle when step_delays is True.
    irq_source : Callable, optional
        Invoked for each clock cycle, including delay cycles, to obtain the current IRQ flags. The
        given State has the flags as left by the program, which can be returned with some of them set
        or cleared to act on behalf of the processor or another state machine.
    auto_pull : bool, optional
        Automatically refill the Output Shift Reigster (OSR) from its associated FIFO when True.
    auto_push : bool, optional
        Automatically transfer the Input Shift Register (ISR) into its associated FIFO when True.
    pull_threshold : int, optional
        Number of bits shifted out of Output Shift Register (OSR) before it is considered empty by
        auto-pull, JMP !OSRE and PULL IFEMPTY.
    push_threshold : int, optional
        Number of bits shifted into Input Shift Register (ISR) before it is considered full by
        auto-push and PUSH IFFULL.
    fifo_join_tx : bool, optional
        Join the FIFOs into one for transmit when True. This leaves no receive FIFO, so that
        PUSH BLOCK and auto-push stall and PUSH NOBLOCK discards the data.
    fifo_join_rx : bool, optional
        Join the FIFOs into one for receive, which holds up to eight words, when True. This leaves no
        transmit FIFO, so that PULL BLOCK and auto-pull stall.
    shift_isr_right : bool, optional
        Shift the Input Shift Reigster (ISR) to the right when True and to the left when False.
    shift_osr_right : bool, optional
        Shift the Output Shift Reigster (OSR) to the right when True and to the left when False.
    in_base : int, optional
        First pin to use for IN, MOV (from PINS) and WAIT PIN instructions.
    out_base : int, optional
        First pin to use for OUT instructions.
    out_count : int, optional
        Number of consecutive pins to write for OUT instructions.
    set_base : int, optional
        First pin to use for SET instructions.
    set_count : int, optional
        Number of consecutive pins to write for SET instructions.
    side_set_base : int, optional
        First pin to use for the side-set.
    side_set_count : int, optional
        Number of consecutive pins to include within the side-set. This does not include the bit that
        enables the side-set when side_set_opt is True.
    side_set_opt : bool, optional
        Only perform the side-set for instructions that enable it when True. This uses one more of the
        bits that are otherwise available for delay cycles.
    side_set_pindirs : bool, optional
        Apply the side-set to the pin directions when True and to the pin values when False.
    jmp_pin : int, optional
        Pin that determines the branch taken by JMP PIN instructions.
    input_delay : bool, optional
        Delay when instructions see the values present on the GPIO pins, as the hardware does, when
        True. This is three clock cycles for incoming signals and four for the program's own outputs,
        or one fewer for JMP PIN and WAIT GPIO.
        The input_source, if any, gets invoked for earlier clock cycles too.
        These are the delays with a clock divider of one, so do not use this with slow_clock.
    input_sync_bypass : int, optional
        Bit mask of the GPIO pins with bypassed input synchronizers, which shortens the above delays
        by two clock cycles. Only used when input_delay is True.
    state_machine : int, optional
        Number of the state machine, which is used by IRQ and WAIT IRQ instructions with REL.
    status_sel : int, optional
        FIFO that determines the STATUS source of MOV instructions: 0 for transmit and 1 for receive.
    status_n : int, optional
        The STATUS source of MOV instructions is all ones when the FIFO selected by status_sel has
        fewer words than this, otherwise it is zero.
    slow_clock : bool, optional
        Emulate a state machine with a clock divider of two or more when True, or of one when False.
        IRQ WAIT ends one clock cycle sooner with the former. Clock cycles are those of the state
        machine in both cases.
    step_delays : bool, optional
        Emulate each delay cycle as a separate step when True, or an instruction together with its
        delay cycles as a single step when False. The former shows what happens meanwhile, such as
        auto-pull refilling the OSR and changes to the GPIO pins. The delay_cycles of a State are
        those that remain, with stop_when being given the opcode of the instruction that follows.
    wrap_target : int, optional
        Program counter value to wrap to when the program counter reaches the wrap_top value.
    wrap_top : int, optional
        Program counter value to wrap from when the program counter reaches the wrap_top value.
        Defaults to len(opcodes) - 1.

    Returns
    -------
    generator
    """
    logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.WARNING)
    logger = logging.getLogger(__name__)

    if pull_threshold < 1 or pull_threshold > 32:
        raise ValueError(
            "emulate() invalid value for keyword argument: 'pull_threshold'"
        )

    if push_threshold < 1 or push_threshold > 32:
        raise ValueError(
            "emulate() invalid value for keyword argument: 'push_threshold'"
        )

    if in_base < 0 or in_base > 31:
        raise ValueError("emulate() invalid value for keyword argument: 'in_base'")

    if out_base < 0 or out_base > 31:
        raise ValueError("emulate() invalid value for keyword argument: 'out_base'")

    if out_count < 0 or out_count > 32:
        raise ValueError("emulate() invalid value for keyword argument: 'out_count'")

    if set_base < 0 or set_base > 31:
        raise ValueError("emulate() invalid value for keyword argument: 'set_base'")

    if set_count < 0 or set_count > 5:
        raise ValueError("emulate() invalid value for keyword argument: 'set_count'")

    if input_sync_bypass < 0 or input_sync_bypass > 0xFFFF_FFFF:
        raise ValueError(
            "emulate() invalid value for keyword argument: 'input_sync_bypass'"
        )

    if state_machine < 0 or state_machine > 3:
        raise ValueError(
            "emulate() invalid value for keyword argument: 'state_machine'"
        )

    if side_set_count < 0 or side_set_count > (4 if side_set_opt else 5):
        raise ValueError(
            "emulate() invalid value for keyword argument: 'side_set_count'"
        )

    if status_sel < 0 or status_sel > 1:
        raise ValueError("emulate() invalid value for keyword argument: 'status_sel'")

    if status_n < 0 or status_n > 15:
        raise ValueError("emulate() invalid value for keyword argument: 'status_n'")

    if stop_when is None:
        raise ValueError("emulate() missing value for keyword argument: 'stop_when'")

    if input_source:
        input_source = _normalize_input_source(logger, input_source)

    shift_isr_method = (
        ShiftRegister.shift_right if shift_isr_right else ShiftRegister.shift_left
    )
    shift_osr_method = (
        ShiftRegister.shift_right if shift_osr_right else ShiftRegister.shift_left
    )

    # Joining the FIFOs gives all of the storage to one of them. Please refer to the FIFO Joining
    # section (3.5.3) within the RP2040 Datasheet for more details.
    if fifo_join_tx:
        receive_fifo_depth = 0
    elif fifo_join_rx:
        receive_fifo_depth = 8
    else:
        receive_fifo_depth = 4

    new_instruction_decoder = NewInstructionDecoder(side_set_count, side_set_opt)

    current_state = initial_state if initial_state else State()

    input_synchronizer = (
        InputSynchronizer(current_state, input_source, input_sync_bypass)
        if input_delay
        else None
    )

    old_instruction_decoder = InstructionDecoder(
        shift_isr_method,
        shift_osr_method,
        in_base,
        out_base,
        out_count,
        set_base,
        set_count,
        jmp_pin,
        pull_threshold,
        push_threshold,
        observe_pins=input_synchronizer.observe if input_synchronizer else None,
        state_machine=state_machine,
        status_sel=status_sel,
        status_n=status_n,
        receive_fifo_depth=receive_fifo_depth,
    )

    if wrap_top is None:
        wrap_top = len(opcodes) - 1

    if fifo_join_tx and current_state.receive_fifo:
        raise ValueError(
            "emulate() initial_state has a receive_fifo with contents, which requires"
            " 'fifo_join_tx' to be False"
        )

    if fifo_join_rx and current_state.transmit_fifo:
        raise ValueError(
            "emulate() initial_state has a transmit_fifo with contents, which requires"
            " 'fifo_join_rx' to be False"
        )

    irq_flags_clock = current_state.clock
    stalled = False

    while not stop_when(_next_opcode(opcodes, current_state), current_state):
        previous_state = current_state

        if input_source:
            # Values written to a pin while it is an input appear once it becomes an output. Keep them
            # apart, so that they are not lost when the pin takes the value from the input_source.
            if current_state.output_values is None:
                current_state = replace(
                    current_state, output_values=current_state.pin_values
                )

            current_state = _drive_output_pins(
                replace(current_state, pin_values=input_source(current_state))
            )

        if irq_source:
            # Catch up with the delay cycles, if any, since the flags may have changed meanwhile
            for clock in range(irq_flags_clock, current_state.clock + 1):
                irq_flags = irq_source(replace(current_state, clock=clock)) & 0xFF
                current_state = replace(current_state, irq_flags=irq_flags)

            irq_flags_clock = current_state.clock + 1

        # The hardware leaves the waiting state of IRQ WAIT one system clock cycle after the flag has
        # been cleared. That takes up a whole cycle of the state machine, unless it has a slower clock.
        if slow_clock and old_instruction_decoder.irq_wait_finished(current_state):
            _, delay_value = _extract_delay_and_side_set_from_opcode(
                _next_opcode(opcodes, current_state), side_set_count, side_set_opt
            )
            current_state = replace(current_state, irq_wait_opcode=None)
            stalled = False

            if step_delays:
                current_state = replace(current_state, delay_cycles=delay_value)
            elif delay_value > 0:
                current_state = replace(
                    current_state, clock=current_state.clock + delay_value
                )

                if input_synchronizer:
                    input_synchronizer.record(previous_state.clock + 1, current_state)

                yield (previous_state, current_state)
                continue

            if current_state.delay_cycles == 0 and stop_when(
                _next_opcode(opcodes, current_state), current_state
            ):
                return

        if current_state.delay_cycles > 0:
            # The OSR gets refilled during the delay cycles too
            if auto_pull:
                current_state = _refill_output_shift_register(
                    current_state, pull_threshold
                )

            current_state = replace(
                current_state,
                clock=current_state.clock + 1,
                delay_cycles=current_state.delay_cycles - 1,
            )

            if input_synchronizer:
                input_synchronizer.record(current_state.clock, current_state)

            yield (previous_state, current_state)
            continue

        opcode = _next_opcode(opcodes, current_state)
        waiting_for_irq = current_state.irq_wait_opcode is not None

        # Take the instruction supplied by OUT EXEC or MOV EXEC, if any. Please refer to the Forced
        # and EXEC'd Instructions section (3.5.7) within the RP2040 Datasheet for more details.
        exec_opcode = current_state.exec_opcode
        if exec_opcode is not None:
            current_state = replace(current_state, exec_opcode=None)

        (side_set_value, delay_value) = _extract_delay_and_side_set_from_opcode(
            opcode, side_set_count, side_set_opt
        )

        instruction = new_instruction_decoder.decode(opcode)

        emulation = (
            old_instruction_decoder.create_emulation(instruction)
            if instruction
            else old_instruction_decoder.decode(opcode)
        )

        if emulation is None:
            return

        condition_met = emulation.condition(current_state)
        if condition_met:
            # Stall the state machine if it attempts to fill an empty OSR and execute 'OUT' within
            # the same clock cycle. Please refer to the Autopull Details section (3.4.5.2) within
            # the RP2040 Datasheet for more details.
            if (
                isinstance(instruction, OutInstruction)
                and auto_pull
                and current_state.output_shift_register.counter >= pull_threshold
            ):
                new_state = None

            # Do nothing if it attempts to execute 'PULL' when the OSR is already full. Please refer
            # to the Autopull Details section (3.5.4.2) in the RP2040 Datasheet for more details.
            elif (
                isinstance(instruction, PullInstruction)
                and auto_pull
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
                and auto_push
                and new_state.input_shift_register.counter >= push_threshold
                and len(new_state.receive_fifo) >= receive_fifo_depth
            ):
                new_state = None

            if new_state is not None:
                current_state = new_state
                stalled = False
            else:
                stalled = True

        # An 'OUT' only refills the OSR within the same clock cycle upon reaching the threshold
        # exactly. The refill takes place on the next clock cycle when it shifts out more than that.
        # This was measured on the RP2040 and differs from the pseudocode in its datasheet.
        refill_postponed = (
            isinstance(instruction, OutInstruction)
            and not stalled
            and (delay_value == 0 or step_delays)
            and current_state.output_shift_register.counter > pull_threshold
        )

        current_state = _apply_side_effects(
            instruction,
            opcode,
            current_state,
            auto_push,
            push_threshold,
            auto_pull and not refill_postponed,
            pull_threshold,
            receive_fifo_depth,
        )

        # TODO: Check that the following still applies when an instruction is stalled
        if side_set_count > 0 and side_set_value is not None:
            apply_side_set = (
                _apply_side_set_to_pin_directions
                if side_set_pindirs
                else _apply_side_set_to_pin_values
            )
            current_state = apply_side_set(
                current_state, side_set_base, side_set_count, side_set_value
            )

        current_state = _drive_output_pins(current_state)

        if stalled:
            # Keep the supplied instruction, if any, until it completes
            if exec_opcode is not None:
                current_state = replace(current_state, exec_opcode=exec_opcode)
        else:
            # The program counter does not advance for supplied instructions. IRQ WAIT advances it
            # before it starts to wait.
            if exec_opcode is None and not waiting_for_irq:
                current_state = _advance_program_counter(
                    emulation, condition_met, wrap_target, wrap_top, current_state
                )

            # This includes the delay cycles of OUT EXEC and MOV EXEC, which take place before the
            # supplied instruction gets executed. The RP2040 Datasheet states that they are ignored
            # but this was found not to be the case when measured on the hardware.
            # Those of IRQ WAIT take place once it has finished waiting.
            if current_state.irq_wait_opcode is None:
                if step_delays:
                    current_state = replace(current_state, delay_cycles=delay_value)
                else:
                    current_state = _apply_delay_value(delay_value, current_state)

        current_state = replace(current_state, clock=current_state.clock + 1)

        if input_synchronizer:
            input_synchronizer.record(previous_state.clock + 1, current_state)

        yield (previous_state, current_state)


def _next_opcode(opcodes: List[int], state: State) -> int:
    if state.irq_wait_opcode is not None:
        return state.irq_wait_opcode

    if state.exec_opcode is not None:
        return state.exec_opcode

    return opcodes[state.program_counter]


def _normalize_input_source(
    logger: logging.Logger, input_source: Callable
) -> Callable[[State], int]:
    parameter_type = _get_input_source_parameter_type(input_source)

    if parameter_type == State:
        return input_source
    elif parameter_type == int:
        return lambda state: input_source(state.clock)
    elif parameter_type is None:
        logger.warning(
            "input_source is missing type hints/annotations and may not work as expected"
        )
        return lambda state: input_source(state.clock)
    else:
        raise ValueError("Unsupported signature for input_source")


def _get_input_source_parameter_type(input_source: Callable):
    parameters = list(inspect.signature(input_source).parameters.values())

    if len(parameters) != 1:
        raise ValueError("Unsupported signature for input_source")

    parameter_type = parameters[0].annotation

    return parameter_type if parameter_type != inspect._empty else None


def _advance_program_counter(
    emulation: Emulation,
    condition_met: bool,
    wrap_bottom: int,
    wrap_top: int,
    state: State,
) -> State:
    if state.program_counter == wrap_top:
        new_pc = wrap_bottom
    else:
        # There are 32 addresses, with the last one being followed by the first
        new_pc = (state.program_counter + 1) & 0x1F

    match emulation.program_counter_advance:
        case ProgramCounterAdvance.ALWAYS:
            return replace(state, program_counter=new_pc)
        case ProgramCounterAdvance.WHEN_CONDITION_MET if condition_met:
            return replace(state, program_counter=new_pc)
        case ProgramCounterAdvance.WHEN_CONDITION_NOT_MET if not condition_met:
            return replace(state, program_counter=new_pc)
        case _:
            return state


def _apply_delay_value(delay_value: int, state: State) -> State:
    return replace(state, clock=state.clock + delay_value)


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


def _drive_output_pins(state: State) -> State:
    """Updates the pins that are outputs with the values written to them."""

    if state.output_values is None:
        return state

    masked_outputs = state.output_values & state.pin_directions
    masked_inputs = state.pin_values & ~state.pin_directions

    return replace(state, pin_values=masked_outputs | masked_inputs)
