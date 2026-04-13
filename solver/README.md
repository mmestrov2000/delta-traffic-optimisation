# Solver folder

This is the designated slot for traffic-signal optimization code. Drop your
algorithm in `solver_template.py` (or copy it and rename) and run it to
produce a `solutions/<name>.txt` file. The simulator validates and scores
that file with no further coupling to your code.

## Inputs (read-only)

All under `data/`:

| File              | Purpose                                              |
|-------------------|------------------------------------------------------|
| `graph.txt`       | Network topology (nodes, directed edges, lanes, speed) |
| `graph_coords.txt`| UTM coordinates for every node                       |
| `traffic_lights.txt` | Which 341 nodes are signalized                    |
| `test_trips.txt`  | 5215 vehicle trips (departure, origin, dest)         |
| `closed_edges.txt`| Edges closed in the window `[1800, 10000)`           |

Optional inputs your solver may consume:

* `--warm-start solutions/prev.txt` — previous timings to seed local search
* `--flows solutions/prev.flows.json` — per-edge / per-(node,source) flows
  written by a prior simulator run

## Output

Exactly one solution file in the format described in
`problem_statement.pdf`:

```
341
<node> <P> <offset>
<g1> <c1> <s1...>
<g2> <c2> <s1...>
...
```

* Lights listed in **ascending node ID** order.
* Each incoming direction must appear in **exactly one** phase, none extra.
* `5 <= green <= 120`, `0 <= offset < cycle`, where
  `cycle = sum(green) + 3 * P`.
* Use `src.io_utils.write_solution()` to be safe — it produces the right
  format automatically.

Run the validator before scoring (the simulator does this for you):

```python
from src.io_utils import load_all
from src.validator import validate
ds = load_all("data")
validate(my_solution, ds)
```

## Reference: minimum useful loop

```bash
# 1. produce a solution
python -m solver.baseline_uniform

# 2. score it (headless)
python -m src.run_sim --solution solutions/baseline.txt

# 3. watch it
python -m src.run_sim --solution solutions/baseline.txt --viz
```

## Tips

* The signal at node `n` must cover **every distinct source node** of the
  incoming edges of `n`. Get them with
  `sorted({g.edges[e].u for e in g.in_edges[n]})`.
* Movements that share an approach (same source) or share an exit (same
  destination) **never conflict**. Use `src.conflict.ConflictTables` to get
  the precomputed conflict matrix per signal — non-conflicting sources can
  share a phase, raising throughput.
* Green durations should roughly track demand on each approach. The
  simulator's `flows.json` is a good starting demand estimate.
* `offset` shifts the cycle in time; coordinating offsets along corridors
  produces "green waves".
