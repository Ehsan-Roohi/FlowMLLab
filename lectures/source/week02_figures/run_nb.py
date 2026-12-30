"""Execute the notebook in an empty folder, save it with outputs, and (extra last cell, removed again) store the arrays for the slides."""
import sys, os, tempfile, time, nbformat
from nbclient import NotebookClient
raw, out, npz = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
nb = nbformat.read(raw, 4); t = time.time()
nb.cells.append(nbformat.v4.new_code_cell("OUT_NPZ = %r\n" % npz + open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dump_cell.py")).read()))
with tempfile.TemporaryDirectory() as d:
    NotebookClient(nb, timeout=1500, kernel_name="python3", resources={"metadata": {"path": d}}).execute()
nb.cells.pop()
for c in nb.cells:
    c.metadata.pop("execution", None)
    if c.cell_type == "code":
        for o in c.outputs:
            if o.output_type == "stream" and o.name == "stderr": print("STDERR", c.id, o.text[:400])
        c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
nbformat.validate(nb); nbformat.write(nb, out); print("notebook ok", round(time.time() - t), "s")
