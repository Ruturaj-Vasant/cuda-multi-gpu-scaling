"""Section, figure and table numbers of the report, in one place, so a moved section cannot leave a stale reference.
Every text module writes S["..."], F["..."] and T["..."] instead of typing a number.
Order of appearance: figures and tables are numbered in the order the PDF shows them; the appendix uses A1, A2, ..."""

# sections (Section 5 follows the path of a byte: one GPU, two GPUs in a machine, machines on a network, slower networks)
S = {
    "kinds": "3.1", "programs": "3.2", "exchange": "3.3", "model": "3.4",
    "links": "5.1", "pagerank": "5.2", "suite": "5.3", "straggler": "5.4",
    "ring": "5.5", "slowlink": "5.6", "accuracy": "5.7", "train": "5.8", "nbody": "5.9", "rank": "5.10",
    "app_tables": "A.1", "nsys": "A.2",
}

F = {
    "hardware": 1, "links": 2, "scaling": 3, "split": 4, "mn_scaling": 5, "mn_slowlink": 6, "accuracy": 7,
    "mn_accuracy": 8, "train": 9, "nbody": 10,
    "nsys": "A1",
}

T = {
    "kinds": 1, "model_inputs": 2, "machines": 3, "mn_split": 4, "breakeven_link": 5, "accuracy": 6,
    "train_breakeven": 7, "rank": 8,
    "ms_per_step": "A1", "split": "A2", "suite": "A3",
}

BOX = {"model": 1}      # the framed model in Section 3.4
