import json

files = [
    "../sky130_fd_sc_hd__inv_1__tt_025C_1v80.lib.json",
    "../sky130_fd_sc_hd__nand2_1__tt_025C_1v80.lib.json",
]

for path in files:
    with open(path) as f:
        data = json.load(f)

    timing = data["pin,Y"]["timing"]
    arcs = timing if isinstance(timing, list) else [timing]

    print(f"=== {path} ===")
    for arc in arcs:
        print("related_pin:", arc.get("related_pin"))
        for table in ["cell_rise,del_1_7_7", "cell_fall,del_1_7_7"]:
            print(table)
            print("  index_1:", arc[table]["index_1"])
            print("  index_2:", arc[table]["index_2"])
            print("  values:", arc[table]["values"])