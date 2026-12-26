# (In)Frequently Asked Questions

## How can incoming signals be modelled?

The `emulate()` function takes an optional `input_source` parameter to a
function or other callable object. This will be invoked before each instruction
and is expected to return the values that are present on _all_ of the GPIO pins
at that time. The example below toggles the value present on GPIO pin 0 with
each clock cycle.

```python
from pioemu import emulate, State

program = [0xA020]  # mov pins, x

def incoming_signals(state: State) -> int:
    return 1 - (state.clock % 2)  # Toggle the value present on GPIO 0

for before, after in emulate(
    program, input_source=incoming_signals, stop_when=lambda _, state: state.clock > 3
):
    print(f"[{after.clock}] GPIO: {before.pin_values:b} -> {after.pin_values:b}")
```

An `input_source` can be defined to take either a `State` object or an `int`
value (which represents the current clock cycle). The following implementation
is equivalent to the one in the example above.

```python
def incoming_signals(clock: int) -> int:
    return 1 - (clock % 2)  # Toggle the value present on GPIO 0
```

## How can several state machines be emulated?

Use a `PioBlock` instead of `emulate()`. It has up to four state machines, which
share the instruction memory, the GPIO pins and the IRQ flags. In the example
below, one state machine waits for a signal from the other.

```python
from pioemu import PioBlock, StateMachineConfig

program = [
    0x80A0,  # pull block
    0x6020,  # out x, 32
    0xC000,  # irq set 0
    0x20C0,  # wait 1 irq 0
    0xE001,  # set pins, 1
]

block = PioBlock(
    program,
    [
        StateMachineConfig(start=0, wrap_target=0, wrap_top=2),
        StateMachineConfig(start=3, wrap_target=3, wrap_top=4),
    ],
)

block.put(0, 1234)  # Write to the transmit FIFO of state machine 0

for _ in range(6):
    cycle = block.step()
    machine = cycle.state_machines[1]
    print(f"[{cycle.before.clock}] {machine.activity.name}, address {machine.address}")
```

Each call to `step()` emulates one cycle of the system clock, and returns the
state before and after it together with what each state machine did. Between the
steps, `put()`, `get()`, `set_inputs()`, `set_irq_flags()` and
`clear_irq_flags()` act on behalf of the processor and the outside world.

A state never changes once obtained, so keep `block.state` and assign it later to
go back to that moment.

Unlike `emulate()`, a `PioBlock` always emulates delay cycles separately and
always includes the delay before changes to the GPIO pins are seen. Use
`get_visible_pins()` for the values that an instruction would see during the next
step.

State machines run at the frequency of the system clock, unless their settings
have a `clock_divider`. All of the state machines and dividers start together,
like when they are enabled with `pio_enable_sm_mask_in_sync()`. A state machine is
`NOT_CLOCKED` during the cycles that its divider skips.

## What happens when several state machines write to the same pins?

The one with the highest number wins when they do so during the same clock cycle.
Otherwise, a pin keeps the value that was written last.

With `out_sticky=True`, a state machine repeats its most recent write on every
clock cycle until it writes something else, so that those with a lower number
cannot change the pins. This includes `OUT`, `MOV` and `SET` instructions but not
the side-set. There is only one such write, so writing to the pin directions ends
the repeated write to the pin values, and the other way around. It continues while
the state machine is stopped, until it gets restarted.

To let go of the pins again, also use `inline_out_en=True`. The bit of the data
with the number `out_en_sel` then determines if an `OUT` or `MOV` instruction
writes to the pins:

```python
StateMachineConfig(out_count=4, out_sticky=True, inline_out_en=True, out_en_sel=4)
```

With these settings, `out pins, 5` with the data `0b1_0110` holds four pins at
`0110`, and with `0b0_0000` it releases them to the other state machines. This does
not apply to `SET` instructions, which always write to the pins.

## How can state machines be stopped, restarted or given an instruction?

A `PioBlock` has methods that correspond to what a program running on the
processor can do. Call them in between steps:

| Method | Function within the Pico SDK |
|---|---|
| `start()` and `stop()` | `pio_set_sm_mask_enabled()` |
| `restart()` | `pio_restart_sm_mask()` |
| `set_clock_divider()` | `pio_sm_set_clkdiv()` |
| `restart_clock_dividers()` | `pio_clkdiv_restart_sm_mask()` |
| `execute()` | `pio_sm_exec()` |
| `clear_fifos()` | `pio_sm_clear_fifos()` |
| `set_opcodes()` | Writing to `pio->instr_mem` |
| `configure()` | `pio_sm_set_config()`, `pio_sm_set_wrap()`, `pio_sm_set_out_pins()` and others |

```python
from pioemu import PioBlock, StateMachineConfig

program = [0xE001, 0xE000]  # set pins, 1 and set pins, 0

block = PioBlock(program, [StateMachineConfig(clock_divider=2)] * 2)
block.stop(1)  # Only state machine 0 runs from now on
block.step()

block.execute(1, 0xE03F)  # set x, 31
block.step()

block.set_clock_divider(1, 4)
block.start(1)
block.restart_clock_dividers()  # Both of them run in sync
block.step()

print(block.state.state_machines[1].x_register)  # 31
print(block.state.controls[1])
```

There are some details to be aware of, all of which were measured on the RP2040:

- A stopped state machine remains as it is, including during a delay. Its clock
  divider keeps running.
- `restart()` neither starts a state machine nor changes its program counter. Use
  `execute()` with a `JMP` instruction for the latter.
- A word gets lost when `restart()` interrupts an instruction that takes it from
  the transmit FIFO, since the instruction is executed again afterwards.
- `clear_fifos()` takes effect during the next step.
- A new clock divider takes effect once the current period has ended.
- `execute()` does not wait for the clock divider. The instruction takes the place
  of whatever the state machine would have done during that cycle, which happens
  afterwards instead. An instruction that stalls holds up the program.

## How can the program or the settings be changed while running?

Use `set_opcodes()` to replace instructions, and `configure()` to change any of the
settings of a state machine apart from its clock divider:

```python
from pioemu import PioBlock, StateMachineConfig

program = [0xE001, 0xE000]  # set pins, 1 and set pins, 0

block = PioBlock(program, [StateMachineConfig()])
block.step()

block.set_opcodes(1, 0xE003)  # The one at address 1 becomes: set pins, 3
block.configure(0, set_base=4)
block.step()

print(f"{block.state.output_values:08b}")  # 00110001
```

Both take effect from the next step, whether the state machine is running, stalled
or stopped:

- An instruction that has stalled is replaced too. One that has completed keeps its
  delay cycles.
- Joining the FIFOs, or separating them, discards the contents of both.
- A write that is repeated because of `out_sticky` moves along with the pin mapping.

The program and settings are part of `block.state`, as `opcodes` and `configs`, so
going back to an earlier state restores these as well.

There are some differences with the hardware, which only matter when a register is
written during the same cycle as an instruction that uses it:

- Most settings of the output pins (`out_base`, `out_count`, `set_base`, `set_count`,
  `side_set_base` and `side_set_pindirs`) already apply to the instruction that was
  executed one cycle earlier, and `in_base` takes effect one cycle later.
- A side-set that takes place while `side_set_count` changes uses the previous count
  for its value and the new one for its pins.
- Turning on `out_sticky` one cycle after a write to the pins also repeats that write.

Beware of `hw_set_bits()`, `hw_clear_bits()` and `hw_xor_bits()` within the Pico SDK.
Using these to change another setting in the `SHIFTCTRL` register of a state machine
with joined FIFOs discards their contents, unlike writing the whole register. Call
`clear_fifos()` as well to emulate that.

## How can I see what happens during delay cycles?

By default, an instruction and its delay cycles are a single step. Set the
`step_delays` parameter of `emulate()` to `True` to get a step for each clock
cycle instead. Anything that takes place meanwhile, such as auto-pull refilling
the OSR or changes to the GPIO pins, then happens at the same clock cycle as it
does on the hardware.

```python
from pioemu import emulate

program = [0xE322, 0xA042]  # set x, 2 [3] and nop

for before, after in emulate(
    program, step_delays=True, stop_when=lambda _, state: state.clock > 4
):
    print(f"[{before.clock}] {after.delay_cycles} delay cycles left")  # 3, 2, 1, 0, 0
```

The program counter already refers to the next instruction during the delay
cycles, and `stop_when` is given the opcode of that instruction. Include
`state.delay_cycles == 0` in a stop condition that uses either of them for the
delay cycles to complete first.

## Why does my program see inputs sooner than it does on the hardware?

By default, instructions see the values present on the GPIO pins immediately.
The hardware passes them through a synchronizer and a register, which takes three
clock cycles, and a program sees its own outputs after four. `JMP PIN` and
`WAIT GPIO` see both one clock cycle sooner. Set the `input_delay` parameter of
`emulate()` to `True` to include these delays.

Setting a bit within the `input_sync_bypass` parameter bypasses the synchronizer
of the corresponding GPIO pin, like the `INPUT_SYNC_BYPASS` register. This
shortens the delays by two clock cycles.

```python
from pioemu import emulate

program = [0x4001]  # in pins, 1

def incoming_signals(clock: int) -> int:
    return int(clock >= 3)  # GPIO 0 goes high at clock cycle 3

for before, after in emulate(
    program,
    input_source=incoming_signals,
    input_delay=True,
    shift_isr_right=False,
    stop_when=lambda _, state: state.clock > 7,
):
    print(f"[{before.clock}] {after.input_shift_register.contents:b}")  # 1 from cycle 6
```

The state machine is assumed to run at the system clock frequency, as clock
dividers are not emulated. When continuing from an `initial_state`, its pins
are taken to have been in that state beforehand.
