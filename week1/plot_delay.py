import json
import matplotlib.pyplot as plt

with open("../sky130_fd_sc_hd__inv_1__tt_025C_1v80.lib.json") as f:
    data = json.load(f)

table = data["pin,Y"]["timing"]["cell_rise,del_1_7_7"]
slews = table["index_1"]
loads = table["index_2"]
delays = table["values"]

for i in [0, 3, 6]:
    plt.plot(loads, delays[i], marker="o", label=f"Input slew = {slews[i]} ns")

plt.title("SKY130 inv_1: Cell Rise Delay vs Output Load")
plt.xlabel("Output Load (pF) [index_2]")
plt.ylabel("Propagation Delay (ns) [values]")
plt.legend()
plt.grid(True)
plt.savefig("delay_vs_load.png", dpi=150)
plt.show()