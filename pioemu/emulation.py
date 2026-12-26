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
from typing import Callable, Generator, List, Tuple

from .state import State
from .state_machine import StateMachine
from .state_machine_config import StateMachineConfig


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
    out_sticky: bool = False,
    inline_out_en: bool = False,
    out_en_sel: int = 0,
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
    out_sticky : bool, optional
        Repeat the most recent write to the pins by an OUT, MOV or SET instruction on each clock cycle
        when True. This ends the effect of a side-set on the same pins after a single clock cycle. It
        matters mostly for a PioBlock, in which other state machines write to the same pins.
    inline_out_en : bool, optional
        Use one of the data bits of OUT and MOV instructions to determine if they write to the pins
        when True. A write that is not enabled ends the one repeated by out_sticky. SET instructions
        always write to the pins.
    out_en_sel : int, optional
        Data bit used by inline_out_en, which counts from the least significant one. It is zero when
        an OUT instruction has fewer bits.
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

    if input_sync_bypass < 0 or input_sync_bypass > 0xFFFF_FFFF:
        raise ValueError(
            "emulate() invalid value for keyword argument: 'input_sync_bypass'"
        )

    if state_machine < 0 or state_machine > 3:
        raise ValueError(
            "emulate() invalid value for keyword argument: 'state_machine'"
        )

    if stop_when is None:
        raise ValueError("emulate() missing value for keyword argument: 'stop_when'")

    if input_source:
        input_source = _normalize_input_source(logger, input_source)

    try:
        config = StateMachineConfig(
            auto_pull=auto_pull,
            auto_push=auto_push,
            pull_threshold=pull_threshold,
            push_threshold=push_threshold,
            fifo_join_tx=fifo_join_tx,
            fifo_join_rx=fifo_join_rx,
            shift_isr_right=shift_isr_right,
            shift_osr_right=shift_osr_right,
            in_base=in_base,
            out_base=out_base,
            out_count=out_count,
            out_sticky=out_sticky,
            inline_out_en=inline_out_en,
            out_en_sel=out_en_sel,
            set_base=set_base,
            set_count=set_count,
            side_set_base=side_set_base,
            side_set_count=side_set_count,
            side_set_opt=side_set_opt,
            side_set_pindirs=side_set_pindirs,
            jmp_pin=jmp_pin,
            status_sel=status_sel,
            status_n=status_n,
            wrap_target=wrap_target,
            wrap_top=wrap_top,
        )
        machine = StateMachine(
            opcodes,
            config,
            number=state_machine,
            initial_state=initial_state,
            input_source=input_source,
            irq_source=irq_source,
            input_delay=input_delay,
            input_sync_bypass=input_sync_bypass,
            slow_clock=slow_clock,
            step_delays=step_delays,
        )
    except ValueError as error:
        raise ValueError(f"emulate() {error}") from None

    while not stop_when(machine.next_opcode, machine.state):
        previous_state = machine.state

        if machine.begin_step() and stop_when(machine.next_opcode, machine.state):
            return

        if not machine.complete_step():
            return

        yield (previous_state, machine.state)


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
