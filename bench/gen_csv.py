import csv

nh = [2, 4, 8, 16, 32, 64, 128, 256, 512]

# name, n_steps_per_ckpt, n_ene_per_ckpt, do_sr_ckpt
strategies = [
    ("None",   0,  0, False),
    ("CSR400", 0,  0, True),
    ("CE50",   0,  1, False),
    ("CS1",    1,  0, False),
    ("CS2",    2,  0, False),
    ("CS5",    5,  0, False),
    ("CS10",  10,  0, False),
    ("CS25",  25,  0, False),
    ("CS50",  50,  0, False),
    ("CE100",  0,  2, False),
    ("CE200",  0,  4, False),
]

# suffix, do_scf_ckpt, use_old_prop, do_prop_ckpt
# configs = [
#     ("scf-ckpt", True,  True,  False),
#     ("new-prop", False, False, False), # doesn't save AD memory, only +80B
#     ("prop-ckpt", False, False,  True),
#     ("scf-prop-ckpt", True,  False, True),
# ]


# suffix, do_scf_ckpt, use_old_prop, do_prop_ckpt, energy_calc_chol_chunk_size
configs = [
    ("y1",          False, True,  False, 1),
    ("y1-scf-prop", True,  False, True,  1),
]

for suffix, scf, old_prop, prop, Y in configs:
    name_csv = f"ckpt-vs-nh-comp-{suffix}"

    with open(f"jobs/{name_csv}.csv", "w") as f:
        writer = csv.writer(f)

        writer.writerow([
            "id", "workdir", "nH", "n_proc", "n_walkers",
            "n_steps_per_ckpt", "n_ene_per_ckpt",
            "do_sr_ckpt", "do_eval_ckpt", "do_nuc_grad",
            "orbital_rotation", "compile_only",
            "do_scf_ckpt", "use_old_prop", "do_prop_ckpt",
            "energy_calc_chol_chunk_size"
        ])

        i = 1
        for name, cs, ce, csr in strategies:
            for n in nh:
                writer.writerow([
                    i, f"runs/{name_csv}/{name}/{n}",
                    n, 1, 100,
                    cs, ce, csr, False, False,
                    True, True,
                    scf, old_prop, prop, Y
                ])
                i += 1

    print(f"Generated {name_csv}.csv: {i - 1} jobs")