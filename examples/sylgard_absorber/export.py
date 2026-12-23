"""Export the k-Wave inputs of a production case (docs/progress/phase-6.md, task 3).

    python3 -m examples.sylgard_absorber.export --case P20_a2_plan --dx 0.3e-3 --out inputs.h5
    python3 -m examples.sylgard_absorber.export --case REF20 --dx 0.3e-3 --out inputs.h5

Case names as in Romain's scripts: REF<n> (water only) or P<n>_a<alpha>_<geometry>.
Preset ``production`` unless ``--preset romain_2026_12``.
"""

import argparse
import re

from examples.sylgard_absorber.case import (Params, build_case, export_inputs, reference_points, truncate,
                                              with_fitted_source)


def parse_case(name):
    """'REF20' -> (plan, 20, 0, False); 'P20_a2_sortie_cone' -> (sortie_cone, 20, 2.0, True)."""
    m = re.fullmatch(r"REF(\d+)", name)
    if m:
        return "plan", int(m.group(1)), 0.0, False
    m = re.fullmatch(r"P(\d+)_a([0-9p]+)_(\w+)", name)
    if not m:
        raise ValueError(f"case name {name!r}: expected REF<n> or P<n>_a<alpha>_<geometry>")
    return m.group(3), int(m.group(1)), float(m.group(2).replace("p", ".")), True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", required=True)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="production", choices=("production", "romain_2026_12"))
    ap.add_argument("--record", default=None, help="comma-separated recorded quantities (default: all of the case)")
    ap.add_argument("--t-end", type=float, default=None,
                    help="stop at this time [s] instead of the full duration (e.g. 130e-6 for full-grid outputs)")
    ap.add_argument("--off-axis", action="store_true",
                    help="keep only the reference points with r > 0 (u_r = 0 on the axis: phase-6.md §3)")
    ap.add_argument("--source-file", default=None,
                    help="JSON file of the fitted source (a, delta in m); default: uniform piston. "
                         "Keep it and the exported file out of the repository")
    a = ap.parse_args(argv)
    geometry, n_cycles, alpha, with_sample = parse_case(a.case)
    params = getattr(Params, a.preset)()
    if a.source_file:
        params = with_fitted_source(params, a.source_file)
    case = build_case(params, geometry, n_cycles, alpha, with_sample, a.dx)
    if a.t_end is not None:
        truncate(case, a.t_end)
    points = [q for q in reference_points(case) if q[1] > 0] if a.off_axis else None
    export_inputs(case, a.out, points=points, record=a.record.split(",") if a.record else None)
    k = case["kgrid"]
    print(f"{a.case} ({a.preset}, dx {a.dx * 1e3:g} mm): {k.Nx} x {k.Ny}, Nt {k.Nt} -> {a.out}")


if __name__ == "__main__":
    main()
