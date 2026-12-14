# Week 1: SKY130 Liberty Timing Tables

## Liberty Delay Table Parameters (`sky130_fd_sc_hd__inv_1` & `sky130_fd_sc_hd__nand2_1`)
- **`index_1` (Input Transition Time / Slew, in ns):** Represents the rows of the lookup table for `sky130_fd_sc_hd__inv_1` and `sky130_fd_sc_hd__nand2_1`. It measures how fast or slow the input signal transitions between 20% and 80% of VDD. Larger `index_1` values (slower input transitions) increase gate delay.
- **`index_2` (Output Load Capacitance, in pF):** Represents the columns of the lookup table. It is the total capacitance (output wire plus downstream gate input pins) that the gate output must charge or discharge. Larger `index_2` values (heavier loads) increase gate delay.
- **`values` (Propagation Delay, in ns):** A `7 x 7` grid storing the 50%-to-50% propagation delay (`cell_rise` for low-to-high output, `cell_fall` for high-to-low output) for each `(index_1, index_2)` pair across both `sky130_fd_sc_hd__inv_1` and `sky130_fd_sc_hd__nand2_1`.

## Delay vs. Output Load (`inv_1` `cell_rise`)
![Delay vs Output Load](delay_vs_load.png)
