"""Generate isp_fmt.h from the fixed-point constants in isp_fixed.py."""

from pathlib import Path

import isp_fixed

STAGE_COMMENTS = {
    "SAT": "all stages",
    "GAIN_FRAC": "DG, WB",
    "CCM_FRAC": "CCM",
    "DEMOSAIC_SHIFT": "demosaic",
    "GAMMA_LUT_SIZE": "GC",
}


def collect_constants(module):
    """Collect public uppercase integer constants from isp_fixed in definition order."""
    constants = []
    for name, value in vars(module).items():
        if (
            not name.startswith("_")
            and name.isupper()
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            constants.append((name, value))
    return constants


def render_header(constants):
    """Render C header text with include guard, <stdint.h>, and #defines."""
    lines = [
        "#ifndef ISP_FMT_H",
        "#define ISP_FMT_H",
        "",
        "#include <stdint.h>",
        "",
    ]
    defs = [f"#define {name} {value}" for name, value in constants]
    pad = max((len(d) for d in defs), default=0) + 2
    for (name, _), d in zip(constants, defs):
        stage = STAGE_COMMENTS.get(name)
        if stage:
            lines.append(f"{d:<{pad}}/* Used by: {stage} */")
        else:
            lines.append(d)
    lines.extend(["", "#endif /* ISP_FMT_H */", ""])
    return "\n".join(lines)


def main():
    out_path = Path(__file__).resolve().parent / "isp_fmt.h"
    constants = collect_constants(isp_fixed)
    header_text = render_header(constants)
    out_path.write_text(header_text, encoding="utf-8")
    print(f"Wrote {out_path.name} with {len(constants)} constants.")


if __name__ == "__main__":
    main()
