"""Collect the modest diagnostic outputs only, not original prediction arrays."""
from pathlib import Path
import zipfile
resolution=Path("resolution_full")
boot=Path("conditional_full")
target=Path("Sepsis_followup_results.zip")
expected=[resolution/f"e1000_r{r:02d}.npz" for r in range(5)]
expected += [resolution/x for x in ("resolution_summary.csv","diagnostic_cells.csv","selection_records.csv","top_pair_diagnostics.csv")]
expected += [resolution/f"e1000_r{r:02d}_derivative_checks.csv" for r in range(5)]
expected += [boot/x for x in ("conditional_bootstrap_summary.csv","conditional_bootstrap_index.csv","conditional_bootstrap_ap.npz")]
missing=[str(f) for f in expected if not f.is_file()]
if missing: raise FileNotFoundError("Missing required outputs:\n"+"\n".join(missing))
with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
    for f in expected: z.write(f,f.as_posix())
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
print(f"{target}: {target.stat().st_size/1024**2:.1f} MiB, {len(expected)} files")
